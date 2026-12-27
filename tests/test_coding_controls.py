"""Negative and positive controls for Coding evidence and grading."""

from pathlib import Path

import pytest

from stoiceval_live.runtime.coding_controls import summarize_controls
from stoiceval_live.runtime.scorer import classify_f2p_check_tiers, compute_stratified_score
from stoiceval_live.runtime.verifier import (
    GradeResult,
    _apply_candidate_patch,
    analyze_junit_checks,
    evaluate_junit_report,
)


def test_tiers_ignore_prose_deleted_lines_and_other_tests():
    patch = """diff --git a/tests/a.py b/tests/a.py
--- a/tests/a.py
+++ b/tests/a.py
@@ -1,3 +1,4 @@
 def test_total():
-    benchmark(total)
+    # property fuzz benchmark
+    assert total([]) == 0, "tracemalloc"
+
diff --git a/tests/b.py b/tests/b.py
--- /dev/null
+++ b/tests/b.py
@@ -0,0 +1,3 @@
+def test_total():
+    benchmark(total)
+
"""
    checks = ["tests/a.py::test_total", "tests/b.py::test_total", "tests/a.py::test_trace"]
    scores = classify_f2p_check_tiers(checks, tests_patch=patch)
    assert [scores[check]["weight"] for check in checks] == [1.0, 2.0, 1.0]
    assert (
        classify_f2p_check_tiers(
            checks[:1], tests_patch="+def test_total():\n+    assert True  # property"
        )[checks[0]]["tier"]
        == "core_contract"
    )


@pytest.mark.parametrize(
    ("verdict", "outcomes", "features"),
    [
        ("pass", {}, ["feature"]),
        ("pass", {"control": "pass"}, []),
        ("pass", {"control": "pass"}, ["feature"]),
        ("fail", {"feature": "pass", "control": "pass"}, ["feature"]),
    ],
)
def test_no_credit_from_counters_empty_features_or_inconsistent_verdict(
    verdict, outcomes, features
):
    result = GradeResult(
        verdict,
        verdict,
        int(verdict == "fail"),
        0,
        "",
        "",
        [],
        check_outcomes=outcomes,
        f2p_passed=1,
        p2p_passed=1,
    )
    score = compute_stratified_score(result, {"f2p_checks": features, "p2p_checks": ["control"]})
    assert not score.strict_resolve and score.gated_fix_rate == 0
    assert not score.integrity_passed


@pytest.mark.parametrize(
    ("rc", "body"),
    [
        (0, '<testcase classname="tests.t" name="test_other"/>'),
        (0, '<testcase classname="tests.t" name="test_a"><failure/></testcase>'),
        (1, '<testcase classname="tests.t" name="test_a"/>'),
        (
            0,
            '<testcase classname="tests.t" name="test_a[0]"/>'
            '<testcase classname="tests.t" name="test_a[1]"><skipped/></testcase>',
        ),
    ],
)
def test_junit_must_match_requested_tests_and_exit_status(tmp_path: Path, rc: int, body: str):
    report = tmp_path / "cases.xml"
    report.write_text(f"<testsuite>{body}</testsuite>")
    status, summary = evaluate_junit_report(report, rc, {"checks": ["tests/t.py::test_a"]})
    assert status == 2 and summary.startswith("NOT_EVALUATED")


def test_vitest_cannot_substitute_a_similarly_named_case(tmp_path):
    report = tmp_path / "cases.xml"
    report.write_text(
        '<testsuite><testcase classname="calc.test.ts" name="suite > sum twice"/></testsuite>'
    )
    assert (
        evaluate_junit_report(report, 0, {"checks": ["calc.test.ts::sum"], "runner": "vitest"})[0]
        == 2
    )


def test_broad_source_globs_cannot_override_exclusions(tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    patch = tmp_path / "change.patch"
    names = ["calc.py", "test_calc.py", "vendor.py"]
    for name in names:
        (work / name).write_text("original\n")
    patch.write_text(
        "".join(
            f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n"
            "@@ -1 +1 @@\n-original\n+changed\n"
            for name in names
        )
    )
    meta = {
        "source_globs": ["**"],
        "test_paths": ["test_calc.py"],
        "excluded_source_globs": ["vendor.py"],
    }
    assert _apply_candidate_patch(meta, patch, work).returncode == 0
    assert [(work / name).read_text() for name in names] == [
        "changed\n",
        "original\n",
        "original\n",
    ]
    assert (
        _apply_candidate_patch({"source_globs": ["not-in-patch/**"]}, patch, work).returncode != 0
    )


def test_same_selector_with_different_parameters_is_not_the_same_execution(tmp_path):
    path = tmp_path / "tests.xml"
    selector = "test_sum.py::test_case"

    def measure(cases):
        path.write_text(
            "<testsuite>"
            + "".join(
                f'<testcase classname="test_sum" name="test_case[{name}]">{body}</testcase>'
                for name, body in cases
            )
            + "</testsuite>"
        )
        digests = {}
        analyze_junit_checks(path, [selector], identities=digests)
        return digests[selector]

    original = measure([("empty", "<failure/>"), ("positive", "")])
    assert original == measure([("positive", ""), ("empty", "")])
    assert original != measure([("positive", "")])
    assert original != measure([("positive", ""), ("negative", "")])
    assert original != measure([("positive", ""), ("empty", "<skipped/>")])


def test_setup_errors_are_diagnostic_not_a_valid_failing_test(tmp_path):
    report = tmp_path / "setup.xml"
    report.write_text(
        '<testsuite><testcase classname="t" name="test_total">'
        '<error message="failed on setup with NotImplementedError: missing stub"/>'
        "</testcase></testsuite>"
    )
    code, detail = evaluate_junit_report(report, 1, {"checks": ["t.py::test_total"]})
    assert code == 2 and "setup" in detail and "NotImplementedError" in detail


def test_mutant_risk_is_exact_for_the_measured_pool_only():
    rows = {
        "one": {"kind": "mutant", "outcome": "survived"},
        "two": {"kind": "mutant", "outcome": "detected"},
        "three": {"kind": "mutant", "outcome": "detected"},
        "crash": {"kind": "mutant", "outcome": "infra_error"},
        "duplicate": {"kind": "alternative", "outcome": "invalid_control"},
    }
    result = summarize_controls(rows)
    assert result["mutants_measured"] == 3 and result["mutant_survival_rate"] == 0.333333
    assert result["unmeasured"] == ["crash", "duplicate"]
    assert result["any_survivor_without_replacement"] == {"1": 0.333333, "2": 0.666667, "3": 1}
    assert result["alternative_rejection_rate"] is None
    assert summarize_controls({})["mutant_survival_rate"] is None


def test_private_only_failure_triggers_arbitration_even_below_weight_threshold():
    meta = {
        "f2p_checks": ["public", "private"],
        "p2p_checks": ["regression"],
        "whitebox_couplings": {"coupled_checks": ["private"]},
    }
    result = GradeResult(
        "fail",
        "FAIL",
        1,
        0,
        "",
        "",
        [],
        check_outcomes={
            "public": "pass",
            "private": "fail",
            "regression": "pass",
        },
    )
    score = compute_stratified_score(result, meta)
    assert score.strict_resolve == 0 and score.gated_fix_rate == 0.5
    assert (
        score.needs_arbitration
        and score.arbitration_reason == "only_whitebox_checks_failed: private"
    )
    result.check_outcomes["public"] = "fail"
    assert not compute_stratified_score(result, meta).needs_arbitration
