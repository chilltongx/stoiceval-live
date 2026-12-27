"""Calibrate Coding verifiers with curator-provided controls on the real test set."""

from __future__ import annotations

from math import comb
from pathlib import Path

from stoiceval_live.runtime.scorer import compute_stratified_score
from stoiceval_live.runtime.verifier import VerifierBackend
from stoiceval_live.utils import sha256_file


def control_patches(task: Path) -> list[Path]:
    """Top-level patches are part of the existing content-addressed package."""
    return sorted(
        path
        for path in task.glob("*.patch")
        if path.name == "mutant.patch" or path.name.startswith(("alternative-", "mutant-"))
    )


def run_controls(
    task: Path,
    out: Path,
    verifier: VerifierBackend,
    meta: dict,
    *,
    expected_cases: dict[str, str] | None = None,
) -> dict:
    """Each control sees exactly the same F2P and P2P selectors as a submission."""
    seen = {sha256_file(task / "reference.patch")}
    rows = {}
    for patch in control_patches(task):
        if patch.is_symlink() or not patch.is_file():
            raise ValueError(f"Expected a regular control patch: {patch.name}")
        kind = "alternative" if patch.name.startswith("alternative-") else "mutant"
        digest = sha256_file(patch)
        row = {"kind": kind, "patch_sha256": digest}
        rows[patch.stem] = row
        if not patch.read_bytes().strip() or digest in seen:
            row.update(outcome="invalid_control", reason="empty_or_duplicate")
            continue
        seen.add(digest)
        result = verifier.grade(task, patch, out / f"{patch.stem}.log", scope="all")
        if digest != sha256_file(patch):
            raise ValueError(f"Control changed during grading: {patch.name}")
        score = compute_stratified_score(result, meta)
        row.update(result.to_dict())
        if result.verdict == "infra_error":
            row["outcome"] = "infra_error"
        elif not score.integrity_passed or not score.f2p_total or not score.p2p_total:
            row.update(outcome="invalid_control", reason=score.gate_failed)
        elif expected_cases is not None and result.case_digests != expected_cases:
            row.update(outcome="invalid_control", reason="test_case_drift")
        elif kind == "alternative":
            row["outcome"] = "accepted" if score.strict_resolve else "rejected"
            failed = {key for key, outcome in result.check_outcomes.items() if outcome == "fail"}
            coupled = set((meta.get("whitebox_couplings") or {}).get("coupled_checks", []))
            if failed and failed <= coupled:
                row["reason"] = "only_whitebox_checks_failed"
        elif score.strict_resolve:
            row["outcome"] = "survived"
        elif result.verdict == "fail":
            row["outcome"] = "detected"
            row["caught_by"] = "f2p" if score.f2p_passed < score.f2p_total else "p2p"
        else:
            row.update(outcome="invalid_control", reason="incomplete_evidence")
    return rows


def summarize_controls(rows: dict) -> dict:
    """Empirical controls only. Never count a broken control as a successful detection."""
    alternatives = [r for r in rows.values() if r["kind"] == "alternative"]
    mutants = [r for r in rows.values() if r["kind"] == "mutant"]
    accepted = sum(r["outcome"] == "accepted" for r in alternatives)
    rejected = [key for key, r in rows.items() if r["outcome"] == "rejected"]
    detected = sum(r["outcome"] == "detected" for r in mutants)
    survived = [key for key, r in rows.items() if r["outcome"] == "survived"]
    positive = accepted + len(rejected)
    negative = detected + len(survived)
    # Exact finite-pool probability of at least one false pass, sampling without replacement.
    sizes = {1 << exponent for exponent in range(negative.bit_length())}
    if negative:
        sizes.add(negative)
    return {
        "alternatives": len(alternatives),
        "alternatives_measured": positive,
        "alternatives_passed": accepted,
        "alternative_rejection_rate": round(len(rejected) / positive, 6) if positive else None,
        "rejected_alternatives": rejected,
        "mutants": len(mutants),
        "mutants_measured": negative,
        "mutants_detected": detected,
        "mutant_survival_rate": round(len(survived) / negative, 6) if negative else None,
        "surviving_mutants": survived,
        "any_survivor_without_replacement": {
            str(k): round(1 - comb(detected, k) / comb(negative, k), 6) for k in sorted(sizes)
        },
        "unmeasured": [
            key for key, row in rows.items() if row["outcome"] in {"infra_error", "invalid_control"}
        ],
        "needs_review": [
            key for key, row in rows.items() if row["outcome"] not in {"accepted", "detected"}
        ],
    }
