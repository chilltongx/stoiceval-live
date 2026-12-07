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
    r"\bdeadlock|\bpanic|\boverflow|\boom|infinite recursion|not backward compatible|"
    r"\bdangerous\b|data loss|\bsecurity\b|\bunsafe\b|doesn'?t work|does not work|\bcannot\b|"
    r"\bcan'?t reuse|\bskips? (its|the|both)|\bdrops?\b|\bstuck\b|\bnull check\b|"
    r"\bhandle none\b|\bNone\b)",
    re.IGNORECASE,
)

_TEST_RE = re.compile(
    r"(add (a |an )?(test|mdtest)|\btest for\b|\bcoverage\b|regression test|diagnostic assertions)",
    re.IGNORECASE,
)

_POLICY_RE = re.compile(
    r"(changelog|not maintained|maintenance burden|out of scope|slippery slope|mixed feelings)",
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

    # 5. policy
    if _POLICY_RE.search(stripped):
        return "policy"

    # 6. preference
    if _PREFERENCE_RE.search(stripped):
        return "preference"

    # 7. question
    if stripped.rstrip().endswith("?") or _QUESTION_START_RE.search(stripped):
        return "question"

    return "unknown"


def assign_label_tier(label: str, severities: list[str]) -> str:
    """Return `drop` when every anchor is trivial for the label, else `needs_gate`."""
    if not severities:
        return "needs_gate"
    if label == "request_changes":
        return "drop" if all(s in DROP_TIER_RC for s in severities) else "needs_gate"
    if label == "reject":
        return "drop" if all(s in DROP_TIER_REJECT for s in severities) else "needs_gate"
    return "needs_gate"
