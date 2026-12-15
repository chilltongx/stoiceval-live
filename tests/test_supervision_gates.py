"""Tests for the 4 adversarial supervision gates, anti-overhinting, and multi-language invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.select.selector import infer_task_mode
from stoiceval_live.supervision.gates import (
    BLIND_PROBE_SCHEMA,
    check_instruction_leakage,
    check_rework_drift,
    compact_test_patch_for_review,
    count_meaningful_pytest_tests,
    count_meaningful_tests,
    extract_baseline_excerpt,
    extract_target_symbols,
    validate_arbitration_verdict,
    validate_review_decision,
)
from stoiceval_live.supervision.review_gates import supervise_review_package


def test_skeptic_cannot_see_label_or_historical_fix(tmp_path: Path) -> None:
    blind = tmp_path / "blind"
    blind.mkdir()
    (blind / "PR_CONTEXT.md").write_text("Public contract")
    (blind / "pr.patch").write_text("diff --git a/pkg.py b/pkg.py\n")
    (tmp_path / "post_review.patch").write_text("private repair")
    (tmp_path / "ground_truth.json").write_text(json.dumps({
        "repo": "sample/project", "task_id": "sample", "pr_number": 1, "label": "merge_ready",
        "changed_files": ["pkg.py"], "anchors": [], "title": "private history",
    }))

    def answer(prompt, instructions, schema, model):
        if model == "skeptic":
            assert set(json.loads(prompt)) == {"context", "patch"}
            assert "private" not in prompt and "merge_ready" not in prompt
            return {"decision": "uncertain", "reason": "ambiguous release contract"}
        return {"decision": "accept", "findings": ["Clear scope"], "improvements": [], "revised_instruction": None}

    result = supervise_review_package(
        tmp_path, llm=CallableLLMProvider(answer), model="curator", skeptic_model="skeptic"
    )
    assert result["decision"] == "reject" and result["skeptic"]["decision"] == "uncertain"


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


def test_anti_localization_leakage_in_bugfix_symptom_mode() -> None:
    ref_patch = """diff --git a/pkg/internal_scheduler.py b/pkg/internal_scheduler.py
--- a/pkg/internal_scheduler.py
+++ b/pkg/internal_scheduler.py
@@ -10,4 +10,6 @@ def dispatch_pending_queue(self, items):
-    return items[0]
+    if not items:
+        return None
+    return items[0]
"""
    tests_patch = """diff --git a/tests/test_client.py b/tests/test_client.py
--- a/tests/test_client.py
+++ b/tests/test_client.py
@@ -1,2 +1,5 @@
+from pkg import Client
+def test_empty_batch():
+    assert Client().submit([]) is None
"""
    # Leaking internal file path and internal modified function not referenced by tests must be blocked
    spoiled_spec = (
        "In `pkg/internal_scheduler.py`, fix `dispatch_pending_queue` so `Client().submit([])` returns None."
    )
    violations = check_instruction_leakage(
        spoiled_spec,
        ref_patch,
        task_mode="bugfix_symptom",
        source_paths=["pkg/internal_scheduler.py"],
        tests_patch=tests_patch,
    )
    assert any("internal source path" in v for v in violations)
    assert any("modified internal symbol" in v for v in violations)

    # Pure symptom spec referencing only the top-level public entry point passes cleanly
    symptom_spec = (
        "Calling `Client().submit([])` currently crashes with IndexError instead of returning `None`."
    )
    assert (
        check_instruction_leakage(
            symptom_spec,
            ref_patch,
            task_mode="bugfix_symptom",
            source_paths=["pkg/internal_scheduler.py"],
            tests_patch=tests_patch,
        )
        == []
    )

    # Reviewer revised_instruction must also be guarded against over-hinting
    decision = {
        "decision": "revise",
        "findings": ["Clarify return value"],
        "improvements": ["Mention None return"],
        "revised_instruction": spoiled_spec,
    }
    with pytest.raises(ValueError, match="over-hinting"):
        validate_review_decision(
            decision,
            {"baseline": {"verdict": "fail"}, "gold": {"verdict": "pass"}},
            reference_patch=ref_patch,
            task_mode="bugfix_symptom",
            source_paths=["pkg/internal_scheduler.py"],
            tests_patch=tests_patch,
        )


def test_task_mode_classification_and_blind_probe_schema() -> None:
    assert infer_task_mode(title="Fix race condition during stream drain", labels=["bug"]) == "bugfix_symptom"
    assert infer_task_mode(title="Optimize parser allocations for large SQL", labels=["performance"]) == "perf_or_refactor"
    assert (
        infer_task_mode(
            title="Add streaming retry policy",
            labels=["enhancement"],
            added_modules=["pkg.retry_policy"],
        )
        == "feature_contract"
    )
    assert set(BLIND_PROBE_SCHEMA["required"]) == {
        "entry_points",
        "expected_behaviors",
        "contract_ambiguities",
        "localization_effort",
        "confidence",
    }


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


def test_multilang_meaningful_test_counting() -> None:
    rust_trivial = "#[test]\nfn test_nop() { assert!(true); }\n"
    rust_real = "#[test]\nfn test_sum() { assert_eq!(add(2, 3), 5); }\n"
    assert count_meaningful_tests(rust_trivial, runner="cargo-nextest") == (0, None)
    assert count_meaningful_tests(rust_real, runner="cargo-nextest") == (1, None)

    go_real = 'func TestSum(t *testing.T) { if add(2, 3) != 5 { t.Fatalf("bad") } }\n'
    assert count_meaningful_tests(go_real, runner="go-test") == (1, None)

    ts_trivial = "it('fake', () => { expect(true).toBe(true); });\n"
    ts_real = "it('real', () => { expect(add(2, 3)).toBe(5); });\n"
    assert count_meaningful_tests(ts_trivial, runner="vitest") == (0, None)
    assert count_meaningful_tests(ts_real, runner="vitest") == (1, None)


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


def test_common_engineering_verbs_not_flagged_as_overhinting(tmp_path: Path) -> None:
    from stoiceval_live.author.authoring import AuthorHold, author_task
    from stoiceval_live.config import EngineConfig
    from stoiceval_live.supervision.gates import check_instruction_leakage
    from stoiceval_live.adapters.llm import TurnResult

    ref_patch = (
        "diff --git a/pkg/core.py b/pkg/core.py\n"
        "--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1,2 +1,4 @@\n"
        "+def validate(x):\n+    return transform(x)\n"
    )
    leaks = check_instruction_leakage(
        "Fix the public parser so inputs validate and transform cleanly.",
        ref_patch,
        task_mode="bugfix_symptom",
        source_paths=["pkg/core.py"],
        tests_patch="from pkg import parse\n",
    )
    assert leaks == []

    # Auto-sanitize retry in author_task should recover from initial path leakage
    src_dir = tmp_path / "src_task"
    src_dir.mkdir()
    (src_dir / "instruction.md").write_text("Fix bug\n", encoding="utf-8")
    (src_dir / "reference.patch").write_text(ref_patch, encoding="utf-8")
    (src_dir / "tests.patch").write_text("diff --git a/tests/t.py b/tests/t.py\n", encoding="utf-8")
    (src_dir / "source.json").write_text(
        '{"id":"t-1","repo":"acme/demo","task_mode":"bugfix_symptom","runner":"pytest","source_paths":["pkg/core.py"],"test_paths":["tests/t.py"],"checks":["tests/t.py::test_x"]}',
        encoding="utf-8",
    )

    class _FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def structured_turn(self, **kwargs):
            self.calls += 1
            inst = (
                "Fix the bug in pkg/core.py."
                if self.calls == 1
                else "Fix the public parser so invalid input raises ValueError."
            )
            return TurnResult(
                data={"decision": "draft", "instruction": inst, "counterexample": "bad input", "mutation": None, "pytest": ""},
                usage={},
                metadata={},
            )

    llm = _FakeLLM()
    out_dir = author_task(src_dir, tmp_path / "work", "key1", llm=llm, config=EngineConfig())
    assert llm.calls == 2
    assert "pkg/core.py" not in (out_dir / "instruction.md").read_text(encoding="utf-8")

    # If second attempt still leaks, AuthorHold is raised
    class _AlwaysLeakyLLM:
        def structured_turn(self, **kwargs):
            return TurnResult(
                data={"decision": "draft", "instruction": "Edit pkg/core.py directly.", "counterexample": "x", "mutation": None, "pytest": ""},
                usage={},
                metadata={},
            )

    with pytest.raises(AuthorHold, match="Draft anti-leakage gate failed"):
        author_task(src_dir, tmp_path / "work2", "key2", llm=_AlwaysLeakyLLM(), config=EngineConfig())
