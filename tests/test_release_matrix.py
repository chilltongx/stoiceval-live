"""Synthetic release controls; these are not benchmark tasks."""

import pytest

from stoiceval_live.runtime.behavior import BehaviorLibrary
from stoiceval_live.runtime.release_matrix import calibrate_release
from stoiceval_live.runtime.scorer import compute_stratified_score
from stoiceval_live.runtime.verifier import GradeResult


def sample(mask):
    checks = {
        "retained": True,
        "feature_1": "pr-01" in mask,
        "feature_2": "pr-02" in mask,
        "test_trap_pr_03": "pr-03" not in mask,
    }
    passed = {name for name, ok in checks.items() if ok}
    return {"ok": True, "passed": passed, "failed": set(checks) - passed}


def build(execute, mode="independent"):
    return calibrate_release(
        ["pr-01", "pr-02"], ["pr-03"], execute, lambda name: name.startswith("test_"), mode
    )


def test_calibration_requires_distinct_witnesses():
    assert build(sample)["a_feature_map"] == {"pr-01": ["feature_1"], "pr-02": ["feature_2"]}

    def shared(mask):
        if sum(pid in mask for pid in ("pr-01", "pr-02")) == 1:
            mask = mask - {"pr-01", "pr-02"}
        return sample(mask)

    with pytest.raises(RuntimeError, match="0 exclusive"):
        build(shared)


@pytest.mark.parametrize("fault", ["missing", "regression", "empty", "infra"])
def test_never_prune_a_passing_baseline(fault):
    def execute(mask):
        row = sample(mask)
        if fault == "empty" or mask:
            row["passed"].discard("retained")
            if fault == "regression":
                row["failed"].add("retained")
            if fault == "infra":
                row["ok"] = False
        return row

    with pytest.raises(RuntimeError, match="drift|Base regression|Empty P2P|Invalid verifier"):
        build(execute)


def test_empty_p2p_never_resolves():
    grade = GradeResult("pass", "PASS", 0, 1, "", "", [], check_outcomes={"test": "pass"})
    score = compute_stratified_score(grade, {"f2p_checks": ["test"], "p2p_checks": []})
    assert not score.p2p_gate_passed and not score.strict_resolve


@pytest.mark.parametrize("name", [
    "tests.dialects.test_postgres.TestPostgres::test_preserve_is_not_null",
    "tests.graph.TestGraph::test_dependency_tree",
    "tests.model.TestModel::test_interaction_history",
])
def test_public_tests_with_reserved_names_remain_regressions(name):
    def execute(mask):
        outcome = sample(mask)
        outcome["passed"].add(name)
        return outcome

    result = build(execute)
    assert name in result["p2p_tests"]
    assert name not in result["guard_tests"]
    assert not any(name in checks for checks in result["preservation_map"].values())


def test_hidden_boundary_case_is_a_regression_gate_on_base_pr_and_combinations():
    check = "test_preserve_pr_01_exact_integer"

    def execute(mask, fault=None):
        outcome = sample(mask)
        outcome["failed" if mask == fault else "passed"].add(check)
        return outcome

    valid = build(execute)
    assert valid["preservation_map"] == {"pr-01": [check], "pr-02": []}
    assert check in valid["p2p_tests"] and check not in valid["b_trap_tests"]
    for group in (set(), {"pr-01"}, {"pr-01", "pr-02"}):
        with pytest.raises(RuntimeError, match="unmodified base|Base regression"):
            build(lambda mask: execute(mask, group))
    check = "test_preserve_pr_03_cannot_qualify"
    with pytest.raises(RuntimeError, match="exactly one A owner"):
        build(execute)


@pytest.mark.parametrize("kind", ["dependency", "conflict"])
def test_interaction_requires_counterfactual_subsets(kind):
    def execute(mask):
        row = sample(mask)
        condition = ("pr-01" in mask) and (("pr-02" in mask) == (kind == "conflict"))
        row["failed" if condition else "passed"].add("test_interaction_guard")
        return row

    report = build(execute, "interaction")
    assert len(report["matrix"]) == 8
    assert report["interactions"][0]["kind"] == kind
    if kind == "conflict":
        assert report["optimal_plans"] == [["pr-01"], ["pr-02"]]
    else:
        assert report["optimal_plans"] == [["pr-01", "pr-02"]]
        assert report["interactions"][0]["minimal_recoveries"] == [["pr-01", "pr-02"]]


def test_independence_does_not_qualify_as_a_hard_task():
    with pytest.raises(RuntimeError, match="witnessed"):
        build(sample, "interaction")


def test_interaction_requires_two_deliverables():
    with pytest.raises(ValueError, match=">=2 A"):
        calibrate_release(["pr-01"], ["pr-03"], sample, bool, "interaction")


def test_interaction_exhausts_seven_prs():
    extra = ["pr-04", "pr-05", "pr-06", "pr-07"]
    seen = set()

    def execute(mask):
        seen.add(mask)
        row = sample(mask)
        for pid in extra:
            row["passed" if pid in mask else "failed"].add(f"feature_{pid}")
        conflict = {"pr-01", "pr-07"} <= mask
        row["failed" if conflict else "passed"].add("test_interaction_guard")
        return row

    report = calibrate_release(
        ["pr-01", "pr-02", *extra],
        ["pr-03"],
        execute,
        lambda name: name.startswith("test_"),
        "interaction",
    )
    assert len(seen) == report["difficulty"]["executed_subsets"] == 128
    assert report["interactions"][0]["minimal_failure"] == ["pr-01", "pr-07"]
    assert report["max_safe_delivery"] == 5


def test_library_deduplicates_and_rejects_fake_repairs():
    library = BehaviorLibrary()
    contract = library.contract("org/app", "empty sum is zero", "docs")
    args = {"contract_id": contract, "task_id": "sum", "base": "base", "checks": ["empty"]}
    defect = library.record(
        "Defect", initial="base", final="bad", outcomes=("pass", "fail"), **args
    )
    fix = {"initial": "bad", "outcomes": ("fail", "pass"), "defect": defect, **args}
    with pytest.raises(ValueError, match="roll back"):
        library.record("Fix", final="base", **fix)
    with pytest.raises(ValueError, match="same defect"):
        library.record("Fix", final="repair", **{**fix, "checks": ["not-empty"]})
    library.record("Fix", final="repair", **fix)
    second = BehaviorLibrary()
    second.include(library.export())
    second.include(library.export())
    assert len(second.records) == 2
    library.records[defect]["task_id"] = "different"
    with pytest.raises(ValueError, match="digest mismatch"):
        BehaviorLibrary().include(library.export())
