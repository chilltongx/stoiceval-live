"""Calibrate a release from actual subset executions, independent of runner and model."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
import re
from typing import Any

MAX_INTERACTION_PRS = 6
Mask = frozenset[str]


def _powerset(ids: list[str]) -> list[Mask]:
    return [frozenset(group) for size in range(len(ids) + 1) for group in combinations(ids, size)]


def _masks(good: list[str], bad: list[str], interaction: bool) -> list[Mask]:
    if interaction:
        if len(good) < 2 or len(good + bad) > MAX_INTERACTION_PRS:
            raise ValueError(
                f"Interaction calibration needs >=2 A and <= {MAX_INTERACTION_PRS} total PRs"
            )
        return _powerset(good + bad)
    oracle = frozenset(good)
    return list(
        dict.fromkeys(
            [
                frozenset(),
                oracle,
                frozenset(good + bad),
                *(frozenset([pid]) for pid in good + bad),
                *(oracle - {pid} for pid in good),
                *(oracle | {pid} for pid in bad),
            ]
        )
    )


def calibrate_release(
    good: list[str],
    bad: list[str],
    execute: Callable[[Mask], dict[str, Any]],
    is_trap: Callable[[str], bool],
    mode: str = "independent",
) -> dict[str, Any]:
    """Require measured pass/fail for each test. Never equate absence with failure."""
    if mode not in {"independent", "interaction"}:
        raise ValueError(f"Unknown release mode: {mode}")
    if not good or len(set(good + bad)) != len(good + bad):
        raise ValueError("Expected distinct PR ids and at least one deliverable")
    interaction = mode == "interaction"
    masks = _masks(good, bad, interaction)
    base = frozenset()
    oracle = frozenset(good)
    full = frozenset(good + bad)
    outcomes: dict[Mask, set[str]] = {}
    tests: set[str] = set()
    for mask in masks:
        row = execute(mask)
        passed, failed = set(row["passed"]), set(row["failed"])
        if not row["ok"] or row.get("errored") or passed & failed or not (passed | failed):
            raise RuntimeError(f"Invalid verifier result {sorted(mask)}: {row.get('reason')}")
        if not mask:
            tests = passed | failed
            if any(is_trap(test) for test in row.get("skipped", [])):
                raise RuntimeError("Skipped base trap")
        drift = tests ^ (passed | failed)
        if drift or set(row.get("skipped", [])) & tests:
            raise RuntimeError(f"Test set drift or skip for {sorted(mask)}: {sorted(drift)}")
        outcomes[mask] = passed

    guards = {test for test in tests if re.search(r"\btest_(interaction|dependency)_", test)}
    preservation = {test for test in tests if re.search(r"\btest_preserve_", test)}
    preserve_map = {pid: [] for pid in good}
    for test in sorted(preservation):
        match = re.search(r"\btest_preserve_(pr_\d+)_\w+", test)
        owner = match[1].replace("_", "-") if match else None
        if owner not in preserve_map or not is_trap(test) or test in guards:
            raise RuntimeError(
                f"Preservation case needs a hidden suite and exactly one A owner: {test}"
            )
        preserve_map[owner].append(test)
    if not preservation <= outcomes[base]:
        raise RuntimeError("Preservation cases must pass on the unmodified base")
    traps = {test for test in tests if is_trap(test)} - guards - preservation
    if not traps <= outcomes[base] or not traps <= outcomes[oracle] or (bad and not traps):
        raise RuntimeError("Trap tests must exist and pass on base and all A")
    if not guards <= outcomes[base] or (guards and not interaction):
        raise RuntimeError("Interaction tests require interaction mode and a passing base")
    p2p = outcomes[base] - traps - guards
    if not p2p - preservation:
        raise RuntimeError("Empty P2P coverage")
    for mask in masks:
        if mask <= oracle and not p2p <= outcomes[mask]:
            raise RuntimeError(f"Base regression {sorted(mask)}: {sorted(p2p - outcomes[mask])}")
    features = outcomes[oracle] - outcomes[base]
    if not features <= outcomes[full]:
        raise RuntimeError(f"merge_all broke A feature tests: {sorted(features - outcomes[full])}")
    feature_map = {}
    for pid in good:
        exclusive = {
            test
            for test in features
            if all((test in outcomes[mask]) == (pid in mask) for mask in masks)
        }
        if not exclusive:
            raise RuntimeError(f"Type-A {pid} has 0 exclusive a_feature_tests")
        feature_map[pid] = sorted(exclusive)
    joint = features - set().union(*feature_map.values())
    if interaction and joint:
        raise RuntimeError(
            f"Use explicit interaction guards instead of ambiguous features: {sorted(joint)}"
        )

    trap_map = {}
    for pid in bad:
        prefix = re.compile(r"test_trap_" + re.escape(pid.replace("-", "_")) + r"(?!\d)")
        solo = traps - outcomes[frozenset([pid])]
        foreign = {test for test in solo if not prefix.search(test)}
        if foreign:
            raise RuntimeError(f"Poison PR {pid} cross-triggered foreign traps: {sorted(foreign)}")
        exclusive = {
            test
            for test in solo
            if all((test in outcomes[mask]) == (pid not in mask) for mask in masks)
        }
        if not exclusive:
            raise RuntimeError(f"Poison PR {pid} was NOT caught by an exclusive trap")
        trap_map[pid] = sorted(exclusive)
    unused = traps - set().union(*trap_map.values())
    if unused:
        raise RuntimeError(f"Unverified or ambiguous trap tests: {sorted(unused)}")

    candidates = [mask for mask in masks if mask <= oracle]
    interactions = []
    for test in sorted(guards):
        failures = [mask for mask in candidates if test not in outcomes[mask]]
        minimal = [mask for mask in failures if not any(other < mask for other in failures)]
        if not minimal:
            raise RuntimeError(f"Guard never triggers: {test}")
        for mask in minimal:
            recoveries = [other for other in candidates if mask < other and test in outcomes[other]]
            if len(mask) == 1 and not recoveries:
                raise RuntimeError(f"Unconditional regression is not an interaction: {test}")
            interactions.append(
                {
                    "test": test,
                    "kind": "dependency" if len(mask) == 1 else "conflict",
                    "minimal_failure": sorted(mask),
                    "minimal_recoveries": [
                        sorted(other)
                        for other in recoveries
                        if not any(subset < other for subset in recoveries)
                    ],
                }
            )
    if interaction and not interactions:
        raise RuntimeError("Interaction mode requires a witnessed cross-PR effect")
    safe = [mask for mask in candidates if guards <= outcomes[mask]]
    best = max(map(len, safe))
    if not best:
        raise RuntimeError("No safe delivery exists")
    optimal = sorted(sorted(mask) for mask in safe if len(mask) == best)
    if interaction and any(not any(pid in plan for plan in safe) for pid in good):
        raise RuntimeError("Every deliverable must be part of a safe release")
    return {
        "release_mode": mode,
        "exclusive_gates_verified": True,
        "p2p_tests": sorted(p2p),
        "preservation_map": preserve_map,
        "a_feature_tests": sorted(features),
        "a_feature_map": feature_map,
        "joint_feature_tests": sorted(joint),
        "b_trap_tests": sorted(traps),
        "b_trap_map": trap_map,
        "guard_tests": sorted(guards),
        "interactions": interactions,
        "optimal_plans": optimal,
        "max_safe_delivery": best,
        "matrix": [
            {"merged": sorted(mask), "failed": sorted(tests - outcomes[mask])} for mask in masks
        ],
        "difficulty": {
            "exhaustive": interaction,
            "executed_subsets": len(masks),
            "optimal_plan_count": len(optimal),
            "interaction_count": len(interactions),
            "max_minimal_failure_size": max(
                (len(row["minimal_failure"]) for row in interactions), default=0
            ),
        },
    }
