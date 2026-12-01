"""Tests for the 4 adversarial supervision gates and deterministic invariants."""

from __future__ import annotations

import pytest

from stoiceval_live.supervision.gates import (
    check_instruction_leakage,
    check_rework_drift,
    compact_test_patch_for_review,
    count_meaningful_pytest_tests,
    extract_baseline_excerpt,
    extract_target_symbols,
    validate_arbitration_verdict,
    validate_review_decision,
)


def test_instruction_leakage_blocks_url_verbatim_code_and_private_symbols() -> None:
    ref_patch = """diff --git a/pkg/core.py b/pkg/core.py
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -1,2 +1,5 @@
+def _internal_retry_backoff_helper(attempt: int) -> float:
+    return min(float(2 ** attempt) * 0.25 + 0.0123456789, 30.0)
"""
    bad_spec = (
        "See https://github.com/acme/demo/pull/42 for context.\n"
        "Implement `_internal_retry_backoff_helper` with:\n"
        "return min(float(2 ** attempt) * 0.25 + 0.0123456789, 30.0)\n"
    )
    violations = check_instruction_leakage(bad_spec, ref_patch)
    assert len(violations) == 3

    clean_spec = "Ensure exponential retry backoff is capped at 30 seconds on repeated transient errors."
    assert check_instruction_leakage(clean_spec, ref_patch) == []


def test_rework_anti_drift_blocks_trivial_asserts_and_protected_checks() -> None:
    trivial_pytest = """
def test_fake():
    assert True
"""
    count, err = count_meaningful_pytest_tests(trivial_pytest)
    assert err is None
    assert count == 0

    violations = check_rework_drift(
        original_checks=["tests/test_a.py::test_one", "tests/test_stoiceval_t1.py"],
        drop_checks={"tests/test_a.py::test_one", "tests/test_stoiceval_t1.py"},
        extra_pytest=trivial_pytest,
        new_instruction="Public contract only.",
        reference_patch="",
        source_meta={"stoiceval_added_checks": [{"path": "tests/test_stoiceval_t1.py"}]},
    )
    assert any("protected" in v for v in violations)
    assert any("meaningful pytest" in v for v in violations)

    solid_pytest = """
def test_real_contract():
    from pkg import compute
    assert compute(3) == 9
"""
    ok = check_rework_drift(
        original_checks=["tests/test_a.py::test_one"],
        drop_checks={"tests/test_a.py::test_one"},
        extra_pytest=solid_pytest,
        new_instruction="Public contract only.",
        reference_patch="",
        source_meta={},
    )
    assert ok == []


def test_reviewer_cannot_accept_weak_verifier() -> None:
    decision = {
        "decision": "accept",
        "findings": ["Looks fine"],
        "improvements": [],
        "revised_instruction": None,
    }
    evidence = {
        "baseline": {"verdict": "fail"},
        "gold": {"verdict": "pass"},
        "redteam": {"weak_verifier": True},
    }
    with pytest.raises(ValueError, match="weak_verifier"):
        validate_review_decision(decision, evidence, reference_patch="")


def test_arbitrator_invariant_enforcement() -> None:
    valid = {
        "classification": "JUDGE_BUG",
        "score_eligible": False,
        "evidence": ["tests/test_x.py::test_foo asserts private helper attribute"],
        "recommended_action": "rework_judge",
    }
    validate_arbitration_verdict(valid)

    bad_eligible = {**valid, "score_eligible": True}
    with pytest.raises(ValueError, match="score_eligible"):
        validate_arbitration_verdict(bad_eligible)

    bad_action = {**valid, "recommended_action": "freeze"}
    with pytest.raises(ValueError, match="recommended_action"):
        validate_arbitration_verdict(bad_action)


def test_cassette_compaction_and_symbol_excerpt() -> None:
    blob = "A" * 3000
    patch = f"diff --git a/tests/cassettes/call.yaml b/tests/cassettes/call.yaml\n+++ b/tests/cassettes/call.yaml\n+  body: {blob}\n"
    compacted = compact_test_patch_for_review(patch)
    assert "<encoded cassette data:" in compacted
    assert blob not in compacted

    big_file = "\n".join(
        [f"# filler line {i}" for i in range(400)]
        + ["def parse_retry_header(raw: str) -> int:", "    return int(raw.strip())"]
        + [f"# tail filler {i}" for i in range(400)]
    )
    syms = extract_target_symbols("+    assert parse_retry_header('5') == 5", "Use `parse_retry_header`.")
    excerpt = extract_baseline_excerpt(big_file, symbols=syms, max_chars=2000)
    assert "def parse_retry_header" in excerpt
    assert len(excerpt) <= 2000
