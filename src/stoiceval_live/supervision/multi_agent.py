"""Unified multi-agent review panel: risk tiering, parallel finders, voter denoising.

Shared across StoicEval's three review gates:
1. Track 1: Live-PR task supervision (`review_task`)
2. Track 2a: Maintainer PR Review dataset curation (`supervise_review_package`)
3. Track 2b: Blind Maintainer PR Review evaluation (`review_pr_package_multi_agent`)
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from stoiceval_live.adapters.llm import StructuredLLMProvider, TurnResult
from stoiceval_live.config import (
    DEFAULT_SENSITIVE_PATH_GLOBS,
    VALID_REVIEW_DEPTHS,
    RepoProfile,
    matches_any_glob,
)
from stoiceval_live.memory.pitfall_memory import tokenize_bilingual
from stoiceval_live.supervision.protocol import MessageBus

FINDER_SEVERITIES: tuple[str, ...] = ("blocking", "nit", "pre_existing")
VOTER_VERDICTS: tuple[str, ...] = (
    "confirm",
    "reject",
    "downgrade_nit",
    "mark_pre_existing",
)

FINDER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["lens", "no_issues", "findings"],
    "properties": {
        "lens": {"type": "string"},
        "no_issues": {"type": "boolean"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "id",
                    "severity",
                    "category",
                    "path",
                    "line",
                    "summary",
                    "evidence",
                    "suggested_action",
                ],
                "properties": {
                    "id": {"type": "string"},
                    "severity": {"type": "string", "enum": list(FINDER_SEVERITIES)},
                    "category": {"type": "string"},
                    "path": {"type": "string"},
                    "line": {"type": ["integer", "null"]},
                    "summary": {"type": "string"},
                    "evidence": {"type": "string"},
                    "suggested_action": {"type": "string"},
                },
            },
        },
    },
}

VOTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["votes"],
    "properties": {
        "votes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "finding_id",
                    "verdict",
                    "adjusted_severity",
                    "reason",
                ],
                "properties": {
                    "finding_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": list(VOTER_VERDICTS)},
                    "adjusted_severity": {
                        "type": "string",
                        "enum": list(FINDER_SEVERITIES),
                    },
                    "reason": {"type": "string"},
                },
            },
        },
    },
}

_SEVERITY_RANK: dict[str, int] = {"blocking": 3, "nit": 2, "pre_existing": 1}
_TRANSIENT_ERROR_TOKENS: tuple[str, ...] = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "no_available_provider",
    "timed out",
    "timeout",
    "unexpected_eof",
    "eof occurred",
    "ssl",
    "connection reset",
    "remotedisconnected",
    "llm request failed",
)
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_SECURITY_SIGNAL_RE = re.compile(
    r"\b(?:auth|token|secret|password|passwd|credential|jwt|oauth|crypto|cipher|hmac|"
    r"subprocess|os\.system|popen|shell|eval|exec|pickle|yaml\.load|marshal|sql|"
    r"chmod|chown|symlink|traversal|sanitize|cors|csrf|xss|ssrf|deserialize|unsafe|transmute)\b",
    re.IGNORECASE,
)
_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


@dataclass(frozen=True)
class RiskAssessment:
    """Deterministic risk tier classification for routing review depth."""

    tier: str  # quick | standard | deep
    score: int
    reasons: list[str] = field(default_factory=list)
    matched_sensitive_paths: list[str] = field(default_factory=list)
    override_source: str = "auto"  # auto | repo_profile | config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinderLens:
    """One specialized review perspective executed in parallel by the Finder phase."""

    name: str
    instructions: str
    model: str | None = None
    effort: str | None = None


@dataclass
class MultiAgentPanelResult:
    """Aggregated output of parallel Finders + deduplication + Voter quorum filtering."""

    tier: str
    finders_run: list[dict[str, Any]]
    voters_run: list[dict[str, Any]]
    quorum: int
    raw_findings_count: int
    deduped_findings_count: int
    blocking_candidates_count: int
    confirmed_blocking: list[dict[str, Any]]
    filtered_out: list[dict[str, Any]]
    nits: list[dict[str, Any]]
    pre_existing: list[dict[str, Any]]
    usage: dict[str, int]
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "tier": self.tier,
            "finders_run": self.finders_run,
            "voters_run": self.voters_run,
            "quorum": self.quorum,
            "raw_findings_count": self.raw_findings_count,
            "deduped_findings_count": self.deduped_findings_count,
            "blocking_candidates_count": self.blocking_candidates_count,
            "confirmed_blocking_count": len(self.confirmed_blocking),
            "filtered_noise_count": len(self.filtered_out),
            "nit_count": len(self.nits),
            "pre_existing_count": len(self.pre_existing),
            "confirmed_blocking": self.confirmed_blocking,
            "filtered_out": self.filtered_out,
            "nits": self.nits,
            "pre_existing": self.pre_existing,
            "usage": self.usage,
            "seconds": self.seconds,
        }


def structured_turn_with_retry(
    llm: StructuredLLMProvider,
    *,
    prompt: str,
    instructions: str,
    output_schema: dict[str, Any],
    model: str,
    effort: str,
    timeout_sec: int,
    max_attempts: int = 4,
) -> TurnResult:
    """Call `llm.structured_turn` with exponential backoff on transient relay errors."""
    last_exc: Exception | None = None
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        try:
            return llm.structured_turn(
                prompt=prompt,
                instructions=instructions,
                output_schema=output_schema,
                model=model,
                effort=effort,
                timeout_sec=timeout_sec,
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            transient = any(tok in msg for tok in _TRANSIENT_ERROR_TOKENS)
            if not transient or attempt + 1 >= attempts:
                raise
            time.sleep(2 ** (attempt + 1))
    assert last_exc is not None
    raise last_exc


def normalize_review_path(raw: str) -> str:
    """Normalize repository-relative paths by stripping /, ./, repo/, a/, b/ prefixes."""
    clean = str(raw or "").strip().replace("\\", "/")
    while True:
        prev = clean
        clean = clean.lstrip("/")
        clean = clean.removeprefix("./")
        for prefix in ("repo/", "a/", "b/"):
            clean = clean.removeprefix(prefix)
        if clean == prev:
            break
    return clean


def extract_patch_files(patch_text: str) -> list[str]:
    """Extract unique normalized changed file paths from a unified git diff."""
    paths: list[str] = []
    seen: set[str] = set()
    for line in (patch_text or "").splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                norm = normalize_review_path(parts[3])
                if norm and norm != "/dev/null" and norm not in seen:
                    seen.add(norm)
                    paths.append(norm)
        elif line.startswith("+++ "):
            raw = line[4:].strip()
            if raw and raw != "/dev/null":
                norm = normalize_review_path(raw)
                if norm and norm not in seen:
                    seen.add(norm)
                    paths.append(norm)
    return paths


def count_diff_changed_lines(patch_text: str) -> int:
    """Count added and removed lines in a unified diff (excluding file headers)."""
    total = 0
    for line in (patch_text or "").splitlines():
        if line.startswith(("+++", "---", "diff --git ", "index ")):
            continue
        if line.startswith(("+", "-")):
            total += 1
    return total


def should_run_security_lens(patch_text: str, matched_sensitive_paths: list[str]) -> bool:
    """Zero-token gate: run Security Finder only on sensitive paths or security-signal diffs."""
    if matched_sensitive_paths:
        return True
    return bool(_SECURITY_SIGNAL_RE.search(patch_text or ""))


def extract_patch_hunk_lines(patch_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse unified diff headers and `@@` hunks into 1-based `(start, end)` baseline line intervals."""
    hunks: dict[str, list[tuple[int, int]]] = {}
    current_path: str | None = None
    for line in (patch_text or "").splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            current_path = normalize_review_path(parts[3]) if len(parts) >= 4 else None
            if current_path:
                hunks.setdefault(current_path, [])
        elif line.startswith("+++ "):
            raw = line[4:].strip()
            if raw and raw != "/dev/null":
                current_path = normalize_review_path(raw)
                if current_path:
                    hunks.setdefault(current_path, [])
        elif current_path and line.startswith("@@ "):
            match = _HUNK_HEADER_RE.match(line)
            if match:
                old_start = max(1, int(match.group(1)))
                old_count = int(match.group(2)) if match.group(2) is not None else 1
                old_end = old_start + max(1, old_count) - 1
                hunks.setdefault(current_path, []).append((old_start, old_end))
    return hunks


def slice_baseline_around_hunks(
    content: str,
    intervals: list[tuple[int, int]],
    *,
    radius: int = 40,
    max_chars: int = 3500,
) -> str:
    """Extract merged verbatim ±radius line windows around diff hunks, capped at max_chars."""
    if len(content) <= max_chars:
        return content
    if not intervals:
        return content[:max_chars]
    lines = content.splitlines()
    if not lines:
        return content[:max_chars]

    expanded: list[tuple[int, int]] = []
    for s, e in intervals:
        lo = max(0, s - 1 - radius)
        hi = min(len(lines), e + radius)
        expanded.append((lo, hi))
    expanded.sort()

    merged: list[tuple[int, int]] = []
    for lo, hi in expanded:
        if merged and lo <= merged[-1][1] + 2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))

    sep = "\n# ... (omitted lines) ...\n"
    selected: list[str] = []
    used = 0
    for lo, hi in merged:
        chunk = f"# lines {lo + 1}-{hi}\n" + "\n".join(lines[lo:hi])
        add_len = len(chunk) + (len(sep) if selected else 0)
        if selected and used + add_len > max_chars:
            break
        selected.append(chunk[:max_chars] if not selected and len(chunk) > max_chars else chunk)
        used += add_len
    return sep.join(selected) if selected else content[:max_chars]


def filter_patch_to_paths(patch_text: str, target_paths: set[str]) -> str:
    """Keep only `diff --git` sections matching normalized `target_paths`; fallback to full patch."""
    if not patch_text or not target_paths:
        return patch_text
    norm_targets = {normalize_review_path(p) for p in target_paths if p}
    if not norm_targets:
        return patch_text
    sections: list[str] = []
    cur_lines: list[str] = []
    cur_keep = False
    saw_header = False

    for line in patch_text.splitlines(keepends=True):
        if line.startswith("diff --git "):
            saw_header = True
            if cur_lines and cur_keep:
                sections.append("".join(cur_lines))
            cur_lines = [line]
            parts = line.split()
            cand_b = normalize_review_path(parts[3]) if len(parts) >= 4 else ""
            cand_a = normalize_review_path(parts[2]) if len(parts) >= 3 else ""
            cur_keep = cand_b in norm_targets or cand_a in norm_targets
        else:
            cur_lines.append(line)
            if line.startswith("+++ ") and not cur_keep:
                raw = line[4:].strip()
                if raw != "/dev/null" and normalize_review_path(raw) in norm_targets:
                    cur_keep = True

    if cur_lines and cur_keep:
        sections.append("".join(cur_lines))
    if not saw_header or not sections:
        return patch_text
    return "".join(sections)


def slice_payload_for_findings(
    payload: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Scope Voter/Synthesizer patch and baseline_files to paths referenced by findings."""
    target_paths = {
        normalize_review_path(str(f.get("path") or ""))
        for f in findings
        if str(f.get("path") or "").strip()
    }
    target_paths.discard("")
    if not target_paths:
        return payload

    scoped = dict(payload)
    patch_excerpt = str(payload.get("pr_patch_excerpt") or "")
    scoped_patch = filter_patch_to_paths(patch_excerpt, target_paths)
    scoped["pr_patch_excerpt"] = scoped_patch

    baseline = payload.get("baseline_files")
    if isinstance(baseline, dict) and baseline:
        matched_base = {
            k: v
            for k, v in baseline.items()
            if normalize_review_path(str(k)) in target_paths or str(k).startswith("caller:")
        }
        if any(not str(k).startswith("caller:") for k in matched_base):
            scoped["baseline_files"] = matched_base
    return scoped


def load_repo_review_guidelines(
    repo_profile: RepoProfile | None,
    *,
    repo_root: Path | None = None,
    max_chars: int = 6000,
) -> str:
    """Merge inline profile guidelines, external REVIEW.md path, and repo REVIEW.md."""
    sections: list[str] = []
    if repo_profile is not None:
        inline = (repo_profile.review_guidelines or "").strip()
        if inline:
            sections.append(inline)
        if repo_profile.review_guidelines_path:
            gpath = Path(repo_profile.review_guidelines_path)
            if not gpath.is_file() and repo_root is not None:
                candidate = repo_root / repo_profile.review_guidelines_path
                if candidate.is_file():
                    gpath = candidate
            if gpath.is_file():
                text = gpath.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    sections.append(text)
    if repo_root is not None:
        root_review = repo_root / "REVIEW.md"
        if root_review.is_file():
            text = root_review.read_text(encoding="utf-8", errors="replace").strip()
            if text and text not in sections:
                sections.append(text)
    merged = "\n\n".join(sections).strip()
    if len(merged) > max_chars:
        return merged[:max_chars].rstrip() + "\n... (truncated)"
    return merged


def sum_usage(usages: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Sum numeric token/usage counters across multiple LLM calls."""
    totals: dict[str, int] = {}
    for usage in usages:
        if not isinstance(usage, dict):
            continue
        for key, val in usage.items():
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                totals[key] = totals.get(key, 0) + int(val)
    return totals


def _resolve_depth_override(
    *,
    computed_tier: str,
    repo_profile: RepoProfile | None,
    depth_override: str,
) -> tuple[str, str]:
    clean_override = (depth_override or "auto").strip().lower()
    if clean_override in VALID_REVIEW_DEPTHS and clean_override != "auto":
        return clean_override, "config"
    if repo_profile is not None:
        prof_depth = (repo_profile.review_depth or "auto").strip().lower()
        if prof_depth in VALID_REVIEW_DEPTHS and prof_depth != "auto":
            return prof_depth, "repo_profile"
    return computed_tier, "auto"


def _filter_non_skipped_paths(
    paths: Iterable[str], repo_profile: RepoProfile | None
) -> list[str]:
    skip_globs = repo_profile.skip_review_globs if repo_profile is not None else ()
    cleaned: list[str] = []
    for raw in paths:
        norm = normalize_review_path(str(raw))
        if not norm:
            continue
        if skip_globs and matches_any_glob(norm, skip_globs):
            continue
        cleaned.append(norm)
    return cleaned


def _match_sensitive_paths(
    paths: list[str], repo_profile: RepoProfile | None
) -> list[str]:
    globs = list(DEFAULT_SENSITIVE_PATH_GLOBS)
    if repo_profile is not None and repo_profile.sensitive_path_globs:
        globs.extend(repo_profile.sensitive_path_globs)
    return [p for p in paths if matches_any_glob(p, globs)]


def assess_task_risk(
    task_dir: Path,
    evidence: dict[str, Any],
    *,
    repo_profile: RepoProfile | None = None,
    depth_override: str = "auto",
) -> RiskAssessment:
    """Deterministically classify a Track-1 task into quick, standard, or deep review."""
    meta_path = task_dir / "source.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    ref_patch = (
        (task_dir / "reference.patch").read_text(encoding="utf-8", errors="replace")
        if (task_dir / "reference.patch").is_file()
        else ""
    )
    tests_patch = (
        (task_dir / "tests.patch").read_text(encoding="utf-8", errors="replace")
        if (task_dir / "tests.patch").is_file()
        else ""
    )

    source_paths = list(meta.get("source_paths") or [])
    effective_paths = _filter_non_skipped_paths(source_paths, repo_profile)
    matched_sensitive = _match_sensitive_paths(effective_paths, repo_profile)

    task_mode = str(meta.get("task_mode") or "feature_contract")
    whitebox = list(meta.get("whitebox_couplings") or [])
    hardware = str(meta.get("hardware") or "cpu").strip().lower()
    total_diff_lines = count_diff_changed_lines(ref_patch) + count_diff_changed_lines(
        tests_patch
    )

    redteam = evidence.get("redteam") if isinstance(evidence.get("redteam"), dict) else {}
    weak_verifier = bool(redteam.get("weak_verifier"))
    mutant = evidence.get("mutant") if isinstance(evidence.get("mutant"), dict) else {}
    mutant_warning = bool(mutant.get("advisory_warning"))
    probe = (
        evidence.get("blind_probe")
        if isinstance(evidence.get("blind_probe"), dict)
        else {}
    )
    ambiguities = list(probe.get("contract_ambiguities") or [])
    probe_conf = str(probe.get("confidence") or "").strip().lower()

    reasons: list[str] = []
    score = 0
    is_deep = False

    if matched_sensitive:
        is_deep = True
        score += 40
        reasons.append(f"sensitive_paths:{','.join(matched_sensitive[:3])}")
    if whitebox:
        is_deep = True
        score += 35
        reasons.append(f"whitebox_couplings:{len(whitebox)}")
    if weak_verifier:
        is_deep = True
        score += 35
        reasons.append("redteam_weak_verifier")
    if probe_conf == "low" or len(ambiguities) >= 2:
        is_deep = True
        score += 30
        reasons.append(
            f"blind_probe_high_risk(conf={probe_conf or 'none'},amb={len(ambiguities)})"
        )
    if hardware not in ("", "cpu"):
        is_deep = True
        score += 25
        reasons.append(f"hardware:{hardware}")
    if len(source_paths) >= 4 or total_diff_lines >= 300:
        is_deep = True
        score += 25
        reasons.append(f"large_scope(files={len(source_paths)},lines={total_diff_lines})")

    if is_deep:
        computed = "deep"
    elif (
        len(source_paths) <= 1
        and total_diff_lines < 80
        and task_mode == "feature_contract"
        and not ambiguities
        and probe_conf not in {"medium", "low"}
        and not weak_verifier
        and not mutant_warning
    ):
        computed = "quick"
        score = max(score, 10)
        reasons.append(
            f"small_clean_feature_contract(files={len(source_paths)},lines={total_diff_lines})"
        )
    else:
        computed = "standard"
        score = max(score, 25)
        if task_mode != "feature_contract":
            reasons.append(f"task_mode:{task_mode}")
        if ambiguities:
            reasons.append(f"contract_ambiguities:{len(ambiguities)}")
        if mutant_warning:
            reasons.append("mutant_advisory_warning")
        if not reasons:
            reasons.append(
                f"standard_scope(files={len(source_paths)},lines={total_diff_lines})"
            )

    final_tier, override_source = _resolve_depth_override(
        computed_tier=computed,
        repo_profile=repo_profile,
        depth_override=depth_override,
    )
    if override_source != "auto":
        reasons.append(f"override:{override_source}={final_tier}")

    return RiskAssessment(
        tier=final_tier,
        score=score,
        reasons=reasons,
        matched_sensitive_paths=matched_sensitive,
        override_source=override_source,
    )


def assess_pr_review_risk(
    *,
    changed_files: list[str],
    patch_text: str,
    hardware: str = "cpu",
    pr_patch_truncated: bool = False,
    label: str | None = None,
    repo_profile: RepoProfile | None = None,
    depth_override: str = "auto",
) -> RiskAssessment:
    """Deterministically classify a Track-2 PR review task into quick, standard, or deep."""
    effective_files = _filter_non_skipped_paths(changed_files, repo_profile)
    matched_sensitive = _match_sensitive_paths(effective_files, repo_profile)
    changed_lines = count_diff_changed_lines(patch_text)
    norm_hw = (hardware or "cpu").strip().lower()

    reasons: list[str] = []
    score = 0
    is_deep = False

    if matched_sensitive:
        is_deep = True
        score += 40
        reasons.append(f"sensitive_paths:{','.join(matched_sensitive[:3])}")
    if norm_hw not in ("", "cpu"):
        is_deep = True
        score += 30
        reasons.append(f"hardware:{norm_hw}")
    if label == "reverted":
        is_deep = True
        score += 35
        reasons.append("label:reverted")
    if pr_patch_truncated:
        is_deep = True
        score += 25
        reasons.append("pr_patch_truncated")
    if len(effective_files) >= 6 or changed_lines >= 400:
        is_deep = True
        score += 25
        reasons.append(
            f"large_diff(files={len(effective_files)},lines={changed_lines})"
        )

    if is_deep:
        computed = "deep"
    elif len(effective_files) <= 2 and changed_lines < 60 and norm_hw in ("", "cpu"):
        computed = "quick"
        score = max(score, 10)
        reasons.append(
            f"small_cpu_diff(files={len(effective_files)},lines={changed_lines})"
        )
    else:
        computed = "standard"
        score = max(score, 25)
        reasons.append(
            f"standard_diff(files={len(effective_files)},lines={changed_lines})"
        )

    final_tier, override_source = _resolve_depth_override(
        computed_tier=computed,
        repo_profile=repo_profile,
        depth_override=depth_override,
    )
    if override_source != "auto":
        reasons.append(f"override:{override_source}={final_tier}")

    return RiskAssessment(
        tier=final_tier,
        score=score,
        reasons=reasons,
        matched_sensitive_paths=matched_sensitive,
        override_source=override_source,
    )


def normalize_finder_output(raw: dict[str, Any], *, lens_name: str) -> list[dict[str, Any]]:
    """Defensively normalize raw Finder JSON into canonical finding dictionaries."""
    if not isinstance(raw, dict):
        return []
    raw_items = raw.get("findings")
    if not isinstance(raw_items, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary") or "").strip()
        if not summary:
            continue
        sev = str(item.get("severity") or "blocking").strip().lower()
        if sev not in FINDER_SEVERITIES:
            sev = "blocking"
        raw_line = item.get("line")
        line: int | None = None
        if isinstance(raw_line, int) and not isinstance(raw_line, bool):
            line = raw_line
        elif isinstance(raw_line, str) and raw_line.strip().isdigit():
            line = int(raw_line.strip())
        normalized.append(
            {
                "id": str(item.get("id") or f"{lens_name}-{idx}").strip(),
                "lens": lens_name,
                "severity": sev,
                "category": str(item.get("category") or "general").strip() or "general",
                "path": normalize_review_path(str(item.get("path") or "")),
                "line": line,
                "summary": summary,
                "evidence": str(item.get("evidence") or "").strip(),
                "suggested_action": str(item.get("suggested_action") or "").strip(),
            }
        )
    return normalized


def _token_set(finding: dict[str, Any]) -> set[str]:
    text = f"{finding.get('summary', '')} {finding.get('evidence', '')}"
    tokens = set(tokenize_bilingual(text))
    if tokens:
        return tokens
    return set(_WORD_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _should_merge_findings(lhs: dict[str, Any], rhs: dict[str, Any]) -> bool:
    if lhs["path"] != rhs["path"]:
        return False
    same_cat = lhs["category"] == rhs["category"]
    close_lines = (
        lhs["line"] is not None
        and rhs["line"] is not None
        and abs(int(lhs["line"]) - int(rhs["line"])) <= 5
    )
    if not (same_cat or close_lines):
        return False
    return _jaccard(_token_set(lhs), _token_set(rhs)) >= 0.45


def deduplicate_findings(raw_findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge duplicate/corroborated findings across Finder lenses and assign F1..FN IDs."""
    clusters: list[dict[str, Any]] = []
    for raw_item in raw_findings:
        item = {
            **raw_item,
            "path": normalize_review_path(str(raw_item.get("path") or "")),
        }
        merged_into: dict[str, Any] | None = None
        for cluster in clusters:
            if _should_merge_findings(cluster, item):
                merged_into = cluster
                break
        if merged_into is None:
            clusters.append(
                {
                    **item,
                    "corroborated_by": [item["lens"]],
                    "perspectives": [
                        {
                            "lens": item["lens"],
                            "summary": item["summary"],
                            "evidence": item["evidence"],
                        }
                    ],
                }
            )
            continue

        if item["lens"] not in merged_into["corroborated_by"]:
            merged_into["corroborated_by"].append(item["lens"])
        merged_into.setdefault("perspectives", []).append(
            {
                "lens": item["lens"],
                "summary": item["summary"],
                "evidence": item["evidence"],
            }
        )
        if _SEVERITY_RANK.get(item["severity"], 0) > _SEVERITY_RANK.get(
            merged_into["severity"], 0
        ):
            merged_into["severity"] = item["severity"]
        if len(item["evidence"]) > len(merged_into["evidence"]):
            merged_into["evidence"] = item["evidence"]
        if len(item["summary"]) > len(merged_into["summary"]):
            merged_into["summary"] = item["summary"]
        if not merged_into["suggested_action"] and item["suggested_action"]:
            merged_into["suggested_action"] = item["suggested_action"]
        if merged_into["line"] is None and item["line"] is not None:
            merged_into["line"] = item["line"]

    deduped: list[dict[str, Any]] = []
    for idx, cluster in enumerate(clusters, start=1):
        entry = dict(cluster)
        entry["id"] = f"F{idx}"
        deduped.append(entry)
    return deduped


def normalize_voter_output(
    raw: dict[str, Any], *, valid_ids: set[str]
) -> dict[str, dict[str, Any]]:
    """Parse one Voter ballot into `{finding_id: {verdict, adjusted_severity, reason}}`."""
    if not isinstance(raw, dict):
        return {}
    votes = raw.get("votes")
    if not isinstance(votes, list):
        return {}
    ballot: dict[str, dict[str, Any]] = {}
    for item in votes:
        if not isinstance(item, dict):
            continue
        fid = str(item.get("finding_id") or "").strip()
        if fid not in valid_ids:
            continue
        verdict = str(item.get("verdict") or "reject").strip().lower()
        if verdict not in VOTER_VERDICTS:
            verdict = "reject"
        adj = str(item.get("adjusted_severity") or "").strip().lower()
        if adj not in FINDER_SEVERITIES:
            if verdict == "confirm":
                adj = "blocking"
            elif verdict == "downgrade_nit":
                adj = "nit"
            elif verdict == "mark_pre_existing":
                adj = "pre_existing"
            else:
                adj = "nit"
        ballot[fid] = {
            "verdict": verdict,
            "adjusted_severity": adj,
            "reason": str(item.get("reason") or "").strip(),
        }
    return ballot


def aggregate_voted_findings(
    deduped_findings: list[dict[str, Any]],
    voter_ballots: list[dict[str, dict[str, Any]]],
    *,
    voter_count: int,
    quorum: int | None = None,
    max_nits: int = 2,
) -> dict[str, Any]:
    """Filter candidate blocking findings via independent Voter ballots."""
    nits: list[dict[str, Any]] = []
    pre_existing: list[dict[str, Any]] = []
    blocking_candidates: list[dict[str, Any]] = []

    for finding in deduped_findings:
        sev = finding.get("severity")
        if sev == "nit":
            nits.append(finding)
        elif sev == "pre_existing":
            pre_existing.append(finding)
        else:
            blocking_candidates.append(finding)

    if voter_count <= 0:
        eff_quorum = 0
        confirmed = [
            {
                **cand,
                "votes_for": 0,
                "votes_total": 0,
                "voter_reasons": [],
            }
            for cand in blocking_candidates
        ]
        return {
            "quorum": eff_quorum,
            "blocking_candidates_count": len(blocking_candidates),
            "confirmed_blocking": confirmed,
            "filtered_out": [],
            "nits": nits[: max(0, max_nits)],
            "pre_existing": pre_existing,
        }

    default_quorum = (voter_count // 2) + 1
    eff_quorum = max(
        1,
        min(voter_count, quorum if quorum is not None else default_quorum),
    )

    confirmed_blocking: list[dict[str, Any]] = []
    filtered_out: list[dict[str, Any]] = []

    for cand in blocking_candidates:
        fid = cand["id"]
        votes_for = 0
        downgrade_votes = 0
        pre_existing_votes = 0
        reasons: list[str] = []

        for ballot in voter_ballots:
            vote = ballot.get(fid)
            if not vote:
                continue
            reason = vote.get("reason") or ""
            if reason:
                reasons.append(reason)
            if vote["verdict"] == "confirm" and vote["adjusted_severity"] == "blocking":
                votes_for += 1
            elif vote["verdict"] == "downgrade_nit" or vote["adjusted_severity"] == "nit":
                downgrade_votes += 1
            elif (
                vote["verdict"] == "mark_pre_existing"
                or vote["adjusted_severity"] == "pre_existing"
            ):
                pre_existing_votes += 1

        enriched = {
            **cand,
            "votes_for": votes_for,
            "votes_total": len(voter_ballots),
            "voter_reasons": reasons,
        }
        if votes_for >= eff_quorum:
            confirmed_blocking.append(enriched)
        else:
            if downgrade_votes >= max(1, len(voter_ballots) - votes_for):
                filter_reason = "downgraded_to_nit"
            elif pre_existing_votes >= max(1, len(voter_ballots) - votes_for):
                filter_reason = "marked_pre_existing"
            else:
                filter_reason = "rejected_by_voters"
            filtered_out.append({**enriched, "filter_reason": filter_reason})

    return {
        "quorum": eff_quorum,
        "blocking_candidates_count": len(blocking_candidates),
        "confirmed_blocking": confirmed_blocking,
        "filtered_out": filtered_out,
        "nits": nits[: max(0, max_nits)],
        "pre_existing": pre_existing,
    }


def _effort_for_tier(tier: str, default_effort: str) -> str:
    if tier == "quick":
        return "low"
    if tier == "deep":
        return "high"
    clean = (default_effort or "medium").strip().lower()
    return clean if clean in {"low", "medium", "high"} else "medium"


def _effective_voter_count(tier: str, configured_voters: int) -> int:
    if tier == "quick":
        return 0
    if tier == "standard":
        return 1
    return max(2, configured_voters)


def _voter_role_suffix(v_idx: int, total_voters: int) -> str:
    if total_voters <= 1:
        return ""
    if v_idx == 0:
        return (
            "\n\n[Voter Persona — Scope & False-Positive Skeptic]: "
            "Focus on eliminating false alarms, style/naming nits, pre-existing behavior, "
            "or legitimate localization effort."
        )
    if v_idx == 1:
        return (
            "\n\n[Voter Persona — Contract & Failure-Path Auditor]: "
            "Independently verify concrete failure triggers, edge-case inputs, and downstream contract impact."
        )
    return (
        "\n\n[Voter Persona — Split-Vote Tie-Breaker]: "
        "Prior voters split 1-to-1 on the contested item(s); weigh both opposing arguments against concrete evidence."
    )


def run_multi_agent_review_panel(
    *,
    payload: dict[str, Any],
    lenses: list[FinderLens],
    voter_instructions: str,
    llm: StructuredLLMProvider,
    default_model: str,
    tier: str,
    default_effort: str = "high",
    finder_models: tuple[str, ...] = (),
    voter_models: tuple[str, ...] = (),
    voter_count: int = 2,
    voter_quorum: int | None = None,
    max_workers: int = 3,
    max_nits: int = 2,
    timeout_sec: int = 180,
    message_bus: MessageBus | None = None,
    parent_msg_id: str | None = None,
    scope_voter_payload: bool = False,
    enable_tiebreaker: bool = False,
) -> MultiAgentPanelResult:
    """Execute parallel specialized Finders, deduplicate, and filter via independent Voters."""
    started = time.monotonic()
    tier_effort = _effort_for_tier(tier, default_effort)
    usages: list[dict[str, Any]] = []

    def _run_finder(idx: int, lens: FinderLens) -> tuple[int, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        model = (
            lens.model
            or (finder_models[idx % len(finder_models)] if finder_models else default_model)
        )
        effort = lens.effort or tier_effort
        assign_msg_id: str | None = None
        if message_bus is not None:
            assign_payload = {
                **{k: v for k, v in payload.items() if k != "baseline_files"},
                "baseline_files_count": len(payload.get("baseline_files") or {}),
                "lens": lens.name,
            }
            assign_msg = message_bus.emit(
                sender="orchestrator",
                recipient=f"finder:{lens.name}",
                performative="ASSIGN_REVIEW",
                payload_schema="finder_assignment.v1",
                payload=assign_payload,
                parent_msg_id=parent_msg_id,
                round=1,
            )
            assign_msg_id = assign_msg.msg_id
        finder_prompt = json.dumps({**payload, "lens": lens.name}, ensure_ascii=False)
        t0 = time.monotonic()
        turn = structured_turn_with_retry(
            llm,
            prompt=finder_prompt,
            instructions=lens.instructions,
            output_schema=FINDER_SCHEMA,
            model=model,
            effort=effort,
            timeout_sec=timeout_sec,
        )
        items = normalize_finder_output(turn.data, lens_name=lens.name)
        elapsed = round(time.monotonic() - t0, 2)
        if message_bus is not None:
            message_bus.emit(
                sender=f"finder:{lens.name}",
                recipient="orchestrator",
                performative="FINDING_REPORT",
                payload_schema="finder_report.v1",
                payload={"lens": lens.name, "findings": items},
                parent_msg_id=assign_msg_id,
                round=1,
                metrics={"model": model, "effort": effort, "seconds": elapsed, "usage": turn.usage},
            )
        meta = {
            "lens": lens.name,
            "model": model,
            "effort": effort,
            "raw_count": len(items),
            "seconds": elapsed,
        }
        return idx, meta, items, turn.usage

    finder_results: dict[int, tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]] = {}
    workers = max(1, max_workers)
    if workers > 1 and len(lenses) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(lenses))) as pool:
            futs = [pool.submit(_run_finder, idx, lens) for idx, lens in enumerate(lenses)]
            for fut in as_completed(futs):
                idx, meta, items, usage = fut.result()
                finder_results[idx] = (meta, items, usage)
    else:
        for idx, lens in enumerate(lenses):
            r_idx, meta, items, usage = _run_finder(idx, lens)
            finder_results[r_idx] = (meta, items, usage)

    finders_run: list[dict[str, Any]] = []
    raw_findings: list[dict[str, Any]] = []
    for idx in range(len(lenses)):
        meta, items, usage = finder_results[idx]
        finders_run.append(meta)
        raw_findings.extend(items)
        usages.append(usage)

    deduped = deduplicate_findings(raw_findings)
    blocking_candidates = [f for f in deduped if f.get("severity") == "blocking"]
    dedup_msg_id: str | None = parent_msg_id
    if message_bus is not None:
        dedup_msg = message_bus.emit(
            sender="orchestrator",
            recipient="orchestrator",
            performative="DEDUP_SUMMARY",
            payload_schema="dedup_summary.v1",
            payload={
                "raw_count": len(raw_findings),
                "deduped_count": len(deduped),
                "blocking_candidate_ids": [f["id"] for f in blocking_candidates],
            },
            parent_msg_id=parent_msg_id,
            round=1,
        )
        dedup_msg_id = dedup_msg.msg_id

    eff_voters = _effective_voter_count(tier, voter_count)

    voters_run: list[dict[str, Any]] = []
    ballots: list[dict[str, dict[str, Any]]] = []

    if blocking_candidates and eff_voters > 0:
        voter_base_payload = (
            slice_payload_for_findings(payload, blocking_candidates)
            if scope_voter_payload
            else payload
        )

        def _run_voter(
            v_idx: int,
            target_candidates: list[dict[str, Any]] | None = None,
            extra_context: dict[str, Any] | None = None,
        ) -> tuple[int, dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
            cands = target_candidates if target_candidates is not None else blocking_candidates
            cand_ids = {f["id"] for f in cands}
            model = (
                voter_models[v_idx % len(voter_models)]
                if voter_models
                else default_model
            )
            v_assign_id: str | None = None
            if message_bus is not None:
                v_assign = message_bus.emit(
                    sender="orchestrator",
                    recipient=f"voter:{v_idx}",
                    performative="ASSIGN_REVIEW",
                    payload_schema="voter_assignment.v1",
                    payload={
                        "voter_index": v_idx,
                        "candidate_findings": cands,
                    },
                    parent_msg_id=dedup_msg_id,
                    round=1 if target_candidates is None else 2,
                )
                v_assign_id = v_assign.msg_id
            voter_payload_obj: dict[str, Any] = {
                **voter_base_payload,
                "voter_index": v_idx,
                "candidate_findings": cands,
            }
            if extra_context:
                voter_payload_obj.update(extra_context)
            voter_prompt = json.dumps(voter_payload_obj, ensure_ascii=False)
            eff_inst = voter_instructions + _voter_role_suffix(
                v_idx, max(eff_voters, v_idx + 1)
            )
            t0 = time.monotonic()
            turn = structured_turn_with_retry(
                llm,
                prompt=voter_prompt,
                instructions=eff_inst,
                output_schema=VOTER_SCHEMA,
                model=model,
                effort=tier_effort,
                timeout_sec=timeout_sec,
            )
            ballot = normalize_voter_output(turn.data, valid_ids=cand_ids)
            elapsed = round(time.monotonic() - t0, 2)
            if message_bus is not None:
                message_bus.emit(
                    sender=f"voter:{v_idx}",
                    recipient="orchestrator",
                    performative="VOTE_BALLOT",
                    payload_schema="voter_ballot.v1",
                    payload={"voter_index": v_idx, "ballot": ballot},
                    parent_msg_id=v_assign_id,
                    round=1 if target_candidates is None else 2,
                    metrics={"model": model, "effort": tier_effort, "seconds": elapsed, "usage": turn.usage},
                )
            meta = {
                "voter_index": v_idx,
                "model": model,
                "effort": tier_effort,
                "voted_count": len(ballot),
                "tiebreaker": target_candidates is not None,
                "seconds": elapsed,
            }
            return v_idx, meta, ballot, turn.usage

        voter_results: dict[
            int, tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]
        ] = {}
        if workers > 1 and eff_voters > 1:
            with ThreadPoolExecutor(max_workers=min(workers, eff_voters)) as pool:
                futs = [pool.submit(_run_voter, v_idx) for v_idx in range(eff_voters)]
                for fut in as_completed(futs):
                    v_idx, meta, ballot, usage = fut.result()
                    voter_results[v_idx] = (meta, ballot, usage)
        else:
            for v_idx in range(eff_voters):
                r_idx, meta, ballot, usage = _run_voter(v_idx)
                voter_results[r_idx] = (meta, ballot, usage)

        for v_idx in range(eff_voters):
            meta, ballot, usage = voter_results[v_idx]
            voters_run.append(meta)
            ballots.append(ballot)
            usages.append(usage)

        # Headless 1:1 split tie-breaker: adjudicate contested items via a 3rd deciding ballot
        if enable_tiebreaker and len(ballots) == 2 and voter_quorum is None:
            split_cands: list[dict[str, Any]] = []
            split_notes: dict[str, list[dict[str, str]]] = {}
            for cand in blocking_candidates:
                fid = cand["id"]
                v_for = sum(
                    1
                    for b in ballots
                    if (b.get(fid) or {}).get("verdict") == "confirm"
                    and (b.get(fid) or {}).get("adjusted_severity") == "blocking"
                )
                if v_for == 1:
                    split_cands.append(cand)
                    split_notes[fid] = [
                        {
                            "verdict": str((b.get(fid) or {}).get("verdict") or "abstain"),
                            "reason": str((b.get(fid) or {}).get("reason") or ""),
                        }
                        for b in ballots
                    ]
            if split_cands:
                _, tb_meta, tb_ballot, tb_usage = _run_voter(
                    2,
                    target_candidates=split_cands,
                    extra_context={"prior_split_ballots": split_notes},
                )
                voters_run.append(tb_meta)
                usages.append(tb_usage)
                # For non-split items already unanimously decided (2-0 or 0-2), 2/3 majority preserves them
                ballots.append(tb_ballot)

    agg = aggregate_voted_findings(
        deduped,
        ballots,
        voter_count=len(ballots),
        quorum=voter_quorum,
        max_nits=max_nits,
    )
    if message_bus is not None:
        message_bus.emit(
            sender="orchestrator",
            recipient="synthesizer",
            performative="QUORUM_RESULT",
            payload_schema="quorum_result.v1",
            payload={
                "quorum": agg["quorum"],
                "confirmed_blocking": agg["confirmed_blocking"],
                "filtered_out": agg["filtered_out"],
            },
            parent_msg_id=dedup_msg_id,
            round=1,
        )

    return MultiAgentPanelResult(
        tier=tier,
        finders_run=finders_run,
        voters_run=voters_run,
        quorum=agg["quorum"],
        raw_findings_count=len(raw_findings),
        deduped_findings_count=len(deduped),
        blocking_candidates_count=agg["blocking_candidates_count"],
        confirmed_blocking=agg["confirmed_blocking"],
        filtered_out=agg["filtered_out"],
        nits=agg["nits"],
        pre_existing=agg["pre_existing"],
        usage=sum_usage(usages),
        seconds=round(time.monotonic() - started, 2),
    )
