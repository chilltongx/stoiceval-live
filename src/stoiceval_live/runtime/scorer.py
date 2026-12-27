"""Four-layer stratified grader and scoring engine for long-horizon and stripped tasks.

Layers:
- Layer 0 (Integrity Gate): valid patch, build success, required exports, clean JUnit XML.
- Layer 1 (P2P Regression Gate): strict 100% P2P gate + steep soft penalty curve.
- Layer 2 (F2P Capability Score): tier-weighted Fix Rate (`core_contract`, `edge_error`,
  `integration_e2e`, `non_functional`) alongside binary Strict Resolve@1.
- Layer 3 (Arbitration Trigger): automatically flags high-FixRate non-passing attempts
  (`gated_fix_rate >= 0.70`) for Gate 4b white-box/judge audit.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
import re
from textwrap import dedent
from typing import Any

from stoiceval_live.runtime.verifier import GradeResult, resolve_scoped_checks

DEFAULT_TIER_WEIGHTS: dict[str, float] = {
    "core_contract": 1.0,
    "edge_error": 1.5,
    "integration_e2e": 2.0,
    "non_functional": 2.0,
}

_NON_FUNCTIONAL_PAT = re.compile(
    r"(?<![a-z0-9])(?:race|concurren\w*|thread\w*|deadlock|stress|chaos|hypothesis|fuzz|property|"
    r"perf(?:ormance)?|benchmark|memory|tracemalloc|alloc\w*|complexity|latency|"
    r"throughput|backpressure|scale|load_test)(?![a-z0-9])",
    re.I,
)
_INTEGRATION_PAT = re.compile(
    r"(?:e2e|end_to_end|integration|workflow|pipeline|roundtrip|lifecycle|"
    r"full_stack|multi_step|scenario|end2end)",
    re.I,
)
_EDGE_ERROR_PAT = re.compile(
    r"(?:error|invalid|raises?|exception|edge|empty|none|null|nan|negative|"
    r"boundary|overflow|underflow|timeout|cancel\w*|retry|retries|corrupt|"
    r"malformed|fallback|recover\w*|cleanup|teardown|shutdown|drain|stale)",
    re.I,
)


@dataclass(frozen=True)
class ScoringConfig:
    """Thresholds and weights for the 4-layer stratified scorer."""

    tier_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TIER_WEIGHTS))
    p2p_soft_min_rate: float = 0.98
    p2p_penalty_power: float = 4.0
    arbitration_high_score_threshold: float = 0.70


@dataclass
class StratifiedScore:
    """Structured 4-layer grading outcome for a single candidate attempt."""

    strict_resolve: int  # 1 or 0 (primary hard leaderboard metric)
    gated_fix_rate: float  # weighted F2P rate gated by 100% P2P pass (secondary metric)
    raw_fix_rate: float  # ungated weighted F2P pass rate
    soft_score: float  # diagnostic raw_fix_rate * p2p_penalty
    integrity_passed: bool
    p2p_gate_passed: bool
    non_functional_passed: bool
    p2p_pass_rate: float
    p2p_penalty: float
    f2p_passed: int
    f2p_total: int
    p2p_passed: int
    p2p_total: int
    gate_failed: str | None
    tier_breakdown: dict[str, dict[str, Any]]
    needs_arbitration: bool
    arbitration_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strict_resolve": self.strict_resolve,
            "gated_fix_rate": self.gated_fix_rate,
            "raw_fix_rate": self.raw_fix_rate,
            "soft_score": self.soft_score,
            "integrity_passed": self.integrity_passed,
            "p2p_gate_passed": self.p2p_gate_passed,
            "non_functional_passed": self.non_functional_passed,
            "p2p_pass_rate": self.p2p_pass_rate,
            "p2p_penalty": self.p2p_penalty,
            "f2p_passed": self.f2p_passed,
            "f2p_total": self.f2p_total,
            "p2p_passed": self.p2p_passed,
            "p2p_total": self.p2p_total,
            "gate_failed": self.gate_failed,
            "tier_breakdown": self.tier_breakdown,
            "needs_arbitration": self.needs_arbitration,
            "arbitration_reason": self.arbitration_reason,
        }


def _nonfunctional_tests(patch: str) -> set[str]:
    """Inspect post-image Python calls, never prose, removed code or adjacent files."""
    result = set()
    path = ""
    lines: list[str] = []

    def inspect_hunk() -> None:
        try:
            tree = ast.parse(dedent("\n".join(lines)))
        except (SyntaxError, ValueError, RecursionError):
            return  # Incomplete diff hunk. Use selector evidence only.
        for node in tree.body:
            prefix = f"{path}::" if path else ""
            if isinstance(node, ast.ClassDef):
                prefix += node.name + "::"
                functions = node.body
            else:
                functions = [node]
            for fn in functions:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for call in ast.walk(fn):
                    if not isinstance(call, ast.Call):
                        continue
                    name = (
                        call.func.id
                        if isinstance(call.func, ast.Name)
                        else getattr(call.func, "attr", "")
                    )
                    if _NON_FUNCTIONAL_PAT.search(name):
                        result.add(prefix + fn.name)
                        break

    for line in patch.splitlines():
        if line.startswith(("diff --git ", "+++ ", "@@")):
            if lines:
                inspect_hunk()
                lines.clear()
            if line.startswith("+++ "):
                path = line[4:].split("\t")[0].removeprefix("b/")
            elif line.startswith("diff --git "):
                path = ""
        elif line.startswith(("+", " ")):
            lines.append(line[1:])
    if lines:
        inspect_hunk()
    return result


def classify_f2p_check_tiers(
    f2p_checks: list[str],
    *,
    tests_patch: str = "",
    tier_weights: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Assign each F2P check selector to a capability tier and deterministic weight."""
    weights = tier_weights or DEFAULT_TIER_WEIGHTS
    calls = _nonfunctional_tests(tests_patch)

    result: dict[str, dict[str, Any]] = {}
    for chk in f2p_checks:
        selector = chk.split("[", 1)[0]
        if (
            _NON_FUNCTIONAL_PAT.search(selector)
            or selector in calls
            or selector.partition("::")[2] in calls
        ):
            tier = "non_functional"
        elif _INTEGRATION_PAT.search(selector):
            tier = "integration_e2e"
        elif _EDGE_ERROR_PAT.search(selector):
            tier = "edge_error"
        else:
            tier = "core_contract"
        result[chk] = {
            "tier": tier,
            "weight": float(weights.get(tier, 1.0)),
        }
    return result


def _is_integrity_failure(
    grade_result: GradeResult, meta: dict[str, Any], f2p_checks: list[str], p2p_checks: list[str]
) -> str | None:
    if grade_result.verdict == "infra_error":
        return f"infra_error: {grade_result.summary}"
    summary = grade_result.summary or ""
    for prefix in (
        "INVALID_PATCH",
        "NOT_EVALUATED",
        "FAIL: build_cmd",
        "FAIL: candidate patch conflicts",
        "FAIL: missing public API",
        "FAIL: missing required module",
    ):
        if summary.startswith(prefix):
            return summary

    outcomes = grade_result.check_outcomes or {}
    if not f2p_checks:
        return "missing F2P coverage"
    if grade_result.scope != "all":
        return "incomplete grading scope"
    valid = {"pass", "fail", "skip"} if meta.get("allow_partial_skips") else {"pass", "fail"}
    missing = [c for c in f2p_checks + p2p_checks if outcomes.get(c) not in valid]
    if missing:
        return f"missing or invalid check results: {', '.join(missing[:5])}"
    failed = any(outcomes[c] == "fail" for c in f2p_checks + p2p_checks)
    if grade_result.verdict != ("fail" if failed else "pass") or grade_result.exit_code != int(
        failed
    ):
        return "inconsistent verifier verdict"
    return None


def compute_stratified_score(
    grade_result: GradeResult,
    meta: dict[str, Any],
    *,
    config: ScoringConfig | None = None,
) -> StratifiedScore:
    """Compute the 4-layer stratified score from a `GradeResult` and task `source.json`."""
    cfg = config or ScoringConfig()
    _all_checks, f2p_checks, p2p_checks = resolve_scoped_checks(meta, scope="all")

    raw_weights = meta.get("f2p_weights")
    if isinstance(raw_weights, dict) and raw_weights:
        f2p_spec = {
            chk: {
                "tier": str((raw_weights.get(chk) or {}).get("tier") or "core_contract"),
                "weight": float((raw_weights.get(chk) or {}).get("weight", 1.0)),
            }
            for chk in f2p_checks
        }
    else:
        f2p_spec = classify_f2p_check_tiers(f2p_checks, tier_weights=cfg.tier_weights)

    outcomes = grade_result.check_outcomes or {}
    f2p_total = len(f2p_checks)
    p2p_total = len(p2p_checks)

    # Layer 0: Integrity Gate
    integrity_err = _is_integrity_failure(grade_result, meta, f2p_checks, p2p_checks)
    if not integrity_err and any(
        not math.isfinite(spec["weight"]) or spec["weight"] <= 0 for spec in f2p_spec.values()
    ):
        integrity_err = "invalid F2P weight"
    integrity_passed = integrity_err is None

    if not integrity_passed:
        return StratifiedScore(
            strict_resolve=0,
            gated_fix_rate=0.0,
            raw_fix_rate=0.0,
            soft_score=0.0,
            integrity_passed=False,
            p2p_gate_passed=False,
            non_functional_passed=False,
            p2p_pass_rate=0.0,
            p2p_penalty=0.0,
            f2p_passed=0,
            f2p_total=f2p_total,
            p2p_passed=0,
            p2p_total=p2p_total,
            gate_failed=f"layer0_integrity ({integrity_err})",
            tier_breakdown={},
            needs_arbitration=False,
            arbitration_reason=None,
        )

    # Layer 1: P2P Regression Gate
    if p2p_total == 0:
        p2p_passed = 0
        p2p_pass_rate = 0.0
        p2p_gate_passed = False
        p2p_penalty = 0.0
    else:
        p2p_passed = sum(1 for c in p2p_checks if outcomes.get(c) == "pass")
        p2p_pass_rate = p2p_passed / p2p_total
        p2p_gate_passed = p2p_passed == p2p_total
        if p2p_pass_rate < cfg.p2p_soft_min_rate:
            p2p_penalty = 0.0
        else:
            p2p_penalty = p2p_pass_rate ** cfg.p2p_penalty_power

    # Layer 2: F2P Stratified Capability Score
    tier_stats: dict[str, dict[str, Any]] = {}
    weighted_pass = 0.0
    weighted_total = 0.0
    f2p_passed = 0
    non_func_total = 0
    non_func_passed = 0

    for chk in f2p_checks:
        spec = f2p_spec[chk]
        tier = spec["tier"]
        weight = spec["weight"]
        is_pass = outcomes.get(chk) == "pass"
        weighted_total += weight
        bucket = tier_stats.setdefault(
            tier, {"passed": 0, "total": 0, "weight": weight, "rate": 0.0}
        )
        bucket["total"] += 1
        if tier == "non_functional":
            non_func_total += 1
        if is_pass:
            f2p_passed += 1
            weighted_pass += weight
            bucket["passed"] += 1
            if tier == "non_functional":
                non_func_passed += 1

    for bucket in tier_stats.values():
        bucket["rate"] = round(bucket["passed"] / bucket["total"], 4) if bucket["total"] else 0.0

    raw_fix_rate = round(weighted_pass / weighted_total, 4)
    non_functional_passed = non_func_passed == non_func_total
    gated_fix_rate = raw_fix_rate if p2p_gate_passed else 0.0
    soft_score = round(raw_fix_rate * p2p_penalty, 4)

    all_f2p_passed = f2p_passed == f2p_total and grade_result.verdict == "pass"
    strict_resolve = 1 if (p2p_gate_passed and all_f2p_passed and non_functional_passed) else 0

    gate_failed: str | None = None
    if not p2p_total:
        gate_failed = "layer1_missing_p2p_coverage"
    elif not p2p_gate_passed:
        gate_failed = f"layer1_p2p_regression ({p2p_passed}/{p2p_total} P2P passed)"
    elif not non_functional_passed:
        gate_failed = f"layer2_non_functional ({non_func_passed}/{non_func_total} passed)"
    elif not all_f2p_passed:
        gate_failed = f"layer2_f2p_incomplete ({f2p_passed}/{f2p_total} F2P passed)"

    # Layer 3: High-Score Failure Arbitration Trigger
    needs_arbitration = False
    arbitration_reason: str | None = None
    coupled = set((meta.get("whitebox_couplings") or {}).get("coupled_checks", []))
    failed = [c for c in f2p_checks if outcomes.get(c) != "pass"]
    if p2p_gate_passed and failed and all(c in coupled for c in failed):
        needs_arbitration = True
        arbitration_reason = "only_whitebox_checks_failed: " + ", ".join(failed)
    elif strict_resolve == 0 and gated_fix_rate >= cfg.arbitration_high_score_threshold:
        needs_arbitration = True
        arbitration_reason = (
            f"high_gated_fix_rate ({gated_fix_rate:.2f} >= {cfg.arbitration_high_score_threshold:.2f}) "
            f"with 100% P2P intact — audit for white-box test coupling or spec ambiguity"
        )

    return StratifiedScore(
        strict_resolve=strict_resolve,
        gated_fix_rate=round(gated_fix_rate, 4),
        raw_fix_rate=raw_fix_rate,
        soft_score=soft_score,
        integrity_passed=True,
        p2p_gate_passed=p2p_gate_passed,
        non_functional_passed=non_functional_passed,
        p2p_pass_rate=round(p2p_pass_rate, 4),
        p2p_penalty=round(p2p_penalty, 4),
        f2p_passed=f2p_passed,
        f2p_total=f2p_total,
        p2p_passed=p2p_passed,
        p2p_total=p2p_total,
        gate_failed=gate_failed,
        tier_breakdown=tier_stats,
        needs_arbitration=needs_arbitration,
        arbitration_reason=arbitration_reason,
    )
