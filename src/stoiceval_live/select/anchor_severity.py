"""Deterministic, high-precision severity grading for maintainer review anchors.

Only obvious cases are classified; everything else is `unknown` and is left to the LLM label
adjudication gate. Categories:
  defect | nit | test_coverage | policy | preference | question | unknown
"""

from __future__ import annotations

import re

_SUGGESTION_BLOCK_RE = re.compile(r"```suggestion.*?```", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)

_AI_RE = re.compile(
    r"(\[[^\]]*Review Agent\]|\[by Claude Code\]|\*Found by Claude\*|sglang-bot)",
    re.IGNORECASE,
)

_SEV_NIT_RE = re.compile(r"Severity:\s*\**\s*(nit|style|minor)", re.IGNORECASE)
_SEV_DEFECT_RE = re.compile(r"Severity:\s*\**\s*(high|critical|major|bug)", re.IGNORECASE)

_NIT_RE = re.compile(
    r"(^\s*(nit|minor|optional)\b|\btypo\b|\bspelling\b|no need to change|either way is fine)",
    re.IGNORECASE,
)

_DEFECT_RE = re.compile(
    r"(\bbug\b|\bbroken\b|\bbreaks\b|\bcrash|\bincorrect|\bwrong\b|\bregress|\bleak|\brace\b|"
    r"\bdeadlock|\bpanic|\boverflow|\boom|infinite (recursion|loop)|not backward compatible|"
    r"breaking change|contract violation|api break|\bdangerous\b|data loss|\bsecurity\b|\bunsafe\b|"
    r"use-after-free|sql injection|\bxss\b|path traversal|auth bypass|undefined behavior|"
    r"off-by-one|wrong result|silently ignores?|\bcorrupts?\b|doesn'?t work|does not work|"
    r"\bcannot\b|\bcan'?t reuse|\bskips? (its|the|both)|\bdrops?\b|\bstuck\b|\bnull check\b|"
    r"\bhandle none\b|\bNone\b)",
    re.IGNORECASE,
)

# Words in `_DEFECT_RE` that also appear in ordinary non-technical prose ("None of us want this",
# "we cannot accept", "drops support", "wrong direction"). In technical-only mode they only count
# as defect evidence when no policy / duplicate / stale wording is present.
_WEAK_DEFECT_RE = re.compile(
    r"(\bcannot\b|\bdrops?\b|\bwrong\b|\bbroken\b|\bbreaks\b|\bdangerous\b|\bstuck\b|\bunsafe\b|"
    r"doesn'?t work|does not work|\bcan'?t reuse|\bskips? (its|the|both)|\bnull check\b|"
    r"\bhandle none\b|\bNone\b)",
    re.IGNORECASE,
)

_STRONG_DEFECT_RE = re.compile(
    r"(\bbug\b|\bcrash|\bincorrect|\bregress|\bleak|\brace\b|race condition|\bdeadlock|\bpanic|"
    r"\boverflow|\boom\b|infinite (recursion|loop)|not backward compatible|breaking change|"
    r"contract violation|api break|data loss|\bsecurity\b|use-after-free|sql injection|\bxss\b|"
    r"path traversal|auth bypass|undefined behavior|off-by-one|wrong result|silently ignores?|"
    r"\bcorrupts?\b)",
    re.IGNORECASE,
)

_TEST_RE = re.compile(
    r"(add (a |an )?(test|mdtest)|\btest for\b|\bcoverage\b|regression test|diagnostic assertions)",
    re.IGNORECASE,
)

_DUPLICATE_OR_STALE_RE = re.compile(
    r"(\bduplicate\b|\bsuperseded\b|replaced by|already (fixed|addressed|implemented)|"
    r"closing (as )?(stale|due to inactivity)|\babandoned\b|\bno response\b)",
    re.IGNORECASE,
)

_POLICY_RE = re.compile(
    r"(changelog|not maintained|maintenance burden|out of scope|slippery slope|mixed feelings|"
    r"\broadmap\b|not a priority|don'?t want to support|do not want to support|"
    r"not something we want|\bwon'?t ?fix\b|design philosophy|not planned|no plans to|"
    r"not accepting|feature freeze|against our policy)",
    re.IGNORECASE,
)

_PREFERENCE_RE = re.compile(
    r"(i'?d prefer|i would prefer|i would just|\bpersonally\b|\bmaybe\b|\bconsider\b|"
    r"would be (nicer|cleaner|better)|i wonder|\brename\b)",
    re.IGNORECASE,
)

_QUESTION_START_RE = re.compile(
    r"^\s*(why|do we|does this|is this|should we|can we|could we|wouldn'?t it)\b",
    re.IGNORECASE,
)

DROP_TIER_RC: frozenset[str] = frozenset({"nit", "test_coverage", "policy"})
DROP_TIER_REJECT: frozenset[str] = frozenset({"nit", "test_coverage", "policy", "preference"})


def is_ai_generated(text: str) -> bool:
    return _AI_RE.search(text or "") is not None


def _is_non_technical_wording(stripped: str) -> bool:
    return bool(_DUPLICATE_OR_STALE_RE.search(stripped) or _POLICY_RE.search(stripped))


def is_technical_defect(text: str) -> bool:
    """High-precision defect check used by technical-only mining.

    Stricter than `classify_anchor_severity(...) == "defect"`: strong defect terms (race, leak,
    off-by-one, injection, ...) always count, while weak ones (`cannot`, `drops`, `wrong`, `None`,
    ...) only count when the comment carries no roadmap / policy / duplicate / stale wording.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    if _SEV_NIT_RE.search(raw):
        return False
    if _SEV_DEFECT_RE.search(raw):
        return True
    stripped = _CODE_BLOCK_RE.sub("", raw).strip()
    if _SUGGESTION_BLOCK_RE.search(raw) and len(stripped) < 15:
        return False
    if _NIT_RE.search(raw):
        return False
    if _STRONG_DEFECT_RE.search(stripped):
        return True
    return bool(_WEAK_DEFECT_RE.search(stripped)) and not _is_non_technical_wording(stripped)


def classify_non_technical_reason(text: str) -> str | None:
    """Return a non-technical rejection/closure reason if matched without defect evidence."""
    stripped = _CODE_BLOCK_RE.sub("", (text or "").strip()).strip()
    if not stripped:
        return None
    if is_technical_defect(text):
        return None
    if _DUPLICATE_OR_STALE_RE.search(stripped):
        return "duplicate_or_stale"
    if _POLICY_RE.search(stripped):
        return "roadmap_or_policy"
    if _NIT_RE.search(stripped) or _SEV_NIT_RE.search(text or ""):
        return "style_or_nit"
    return None


def classify_anchor_severity(summary: str) -> str:
    """Classify one maintainer comment; first matching rule wins."""
    text = (summary or "").strip()
    if not text:
        return "unknown"

    # 1. explicit severity labels
    if _SEV_NIT_RE.search(text):
        return "nit"
    if _SEV_DEFECT_RE.search(text):
        return "defect"

    # 2. nit-like
    stripped = _CODE_BLOCK_RE.sub("", text).strip()
    if _SUGGESTION_BLOCK_RE.search(text) and len(stripped) < 15:
        return "nit"
    if _NIT_RE.search(text):
        return "nit"

    # 3. defect keywords
    if _DEFECT_RE.search(stripped):
        return "defect"

    # 4. test requests
    if _TEST_RE.search(stripped):
        return "test_coverage"

    # 5. policy / duplicate / stale / roadmap
    if _DUPLICATE_OR_STALE_RE.search(stripped) or _POLICY_RE.search(stripped):
        return "policy"

    # 6. preference
    if _PREFERENCE_RE.search(stripped):
        return "preference"

    # 7. question
    if stripped.rstrip().endswith("?") or _QUESTION_START_RE.search(stripped):
        return "question"

    return "unknown"


def assign_label_tier(
    label: str,
    severities: list[str],
    *,
    technical_only: bool = False,
) -> str:
    """Return `drop` when anchors do not justify the label, else `needs_gate`.

    When `technical_only=True`, `request_changes` and `reject` require at least one
    explicit `defect`-severity anchor (filtering out preference/question/policy/style noise).
    """
    if technical_only and label in {"request_changes", "reject"}:
        return "needs_gate" if any(s == "defect" for s in severities) else "drop"
    if not severities:
        return "needs_gate"
    if label == "request_changes":
        return "drop" if all(s in DROP_TIER_RC for s in severities) else "needs_gate"
    if label == "reject":
        return "drop" if all(s in DROP_TIER_REJECT for s in severities) else "needs_gate"
    return "needs_gate"
