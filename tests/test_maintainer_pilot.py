"""Synthetic reports for the blind pilot gate. No model calls."""

import hashlib
import json
from copy import deepcopy

import pytest

from stoiceval_live.cli import main
from stoiceval_live.engine.maintainer_pilot import analyze_pilot, archived_layout_audit, pilot_plan
from stoiceval_live.runtime.maintainer_layout import (
    LAYOUT_VERSION,
    aliases,
    audit_positions,
    calibration_digest,
    display_order,
    layout_digest,
    package_digest,
    position_controls,
    rename_mentions,
    restore_submission,
)
from stoiceval_live.runtime.regression_evidence import PROTOCOL, replay_groups, seal_replay
from stoiceval_live.utils import atomic_write_json, sha256_json


def candidate(root, name, pr=11):
    directory = root / name
    ids = [f"pr-{idx:02}" for idx in range(1, 5)]
    atomic_write_json(
        directory / "task.json",
        {
            "task_id": name,
            "repo": "org/repo",
            "prs": [
                {"id": pid, "upstream_pr": pr + idx, "snapshot_ts": "2026-12-02T00:00:00Z"}
                for idx, pid in enumerate(ids)
            ],
        },
    )
    preserve = {}
    mutations = {}
    storage = directory / "hidden/preservation"
    storage.mkdir(parents=True)
    for pid in ids[::2]:
        preserve[pid] = [f"hidden::test_preserve_{pid.replace('-', '_')}_empty"]
        mutant = f"synthetic mutant {pid}".encode()
        (storage / f"{pid}.patch").write_bytes(mutant)
        mutations[pid] = {
            "mutation_sha256": hashlib.sha256(mutant).hexdigest(),
            "killed_by": preserve[pid],
            "repeats": 2,
        }
    atomic_write_json(
        directory / "hidden/ground_truth.json",
        {
            "repo": "org/repo",
            "task_id": name,
            "prs": dict.fromkeys(ids),
            "review_policy": "release-evidence-v2",
            "a_feature_map": {pid: [f"feature_{pid}"] for pid in preserve},
            "p2p_tests": ["original", *[items[0] for items in preserve.values()]],
            "preservation_map": preserve,
            "preservation_controls": mutations,
            "optimal_plans": [ids[::2]],
            "matrix": [{"merged": [pid], "failed": []} for pid in preserve],
        },
    )
    (directory / "instruction.md").write_text("Review each change")
    (directory / "base.tar.gz").write_bytes(b"fixture")
    truth_path = directory / "hidden/ground_truth.json"
    truth = json.loads(truth_path.read_text())
    truth["calibration_digest"] = calibration_digest(directory, truth)
    atomic_write_json(truth_path, truth)
    controls = [
        "reject_all",
        "merge_all",
        "oracle_0",
        "no_findings",
        "file_only",
        "repeat",
        "wrong_decisions",
        "blind_order",
        "rotated_order",
        *[f"preservation_{pid}" for pid in preserve],
    ]
    atomic_write_json(
        directory / "meta-eval.json",
        {
            "passed": True,
            "eligible_for_pilot": True,
            "fingerprint": "frozen",
            "task_id": name,
            "review_policy": "release-evidence-v2",
            "layout_version": LAYOUT_VERSION,
            "order_digest": layout_digest(display_order(ids, "frozen")),
            "package_digest": package_digest(directory),
            "checks": {key: {"passed": True} for key in controls},
        },
    )
    atomic_write_json(directory / "authoring-audit.json", {
        "task_id": name, "audit_policy": "independent-public-contract-v1",
        "package_digest": package_digest(directory),
        "results": [{"pr_id": pid, "audit_complete": True, "status": "clean_no_regression",
                     "audit_passes": [{"role": role, "model": "gpt-6.3-astra", "effort": "medium",
                                      "lookups": [{"request": {"action": "read"}, "paths": ["caller.py"]}]}
                                      for role in ("contract", "functional_regression")]}
                    for pid in preserve],
    })
    return directory


def test_live_holdout_and_cap(tmp_path):
    directories = [candidate(tmp_path, "one"), candidate(tmp_path, "two")]
    plan = pilot_plan(directories, "2026-12-01T00:00:00Z", ["first", "second"])
    assert list(plan["tasks"]) == ["one"]
    assert plan["excluded"][0]["reasons"] == ["overlaps_selected_task"]
    late = pilot_plan(directories, "2026-12-02T00:00:00Z", ["first", "second"])
    assert not late["tasks"]
    assert late["excluded"][0]["reasons"] == ["outside_time_holdout"]
    with pytest.raises(ValueError):
        pilot_plan(directories, "2026-12-01T00:00:00Z", ["first", "second"], limit=3000)


def test_changed_package_cannot_use_previous_receipt(tmp_path):
    folder = candidate(tmp_path, "draft")
    (folder / "instruction.md").write_text("changed")
    plan = pilot_plan([folder], "2026-12-01T00:00:00Z", ["first", "second"])
    assert not plan["tasks"] and plan["excluded"][0]["reasons"] == ["missing_or_stale_controls"]


def test_missing_preservation_cannot_be_hidden_by_refreshing_package_digest(tmp_path):
    folder = candidate(tmp_path, "draft")
    (folder / "hidden/preservation/pr-01.patch").write_bytes(b"unmeasured mutation")
    meta = json.loads((folder / "meta-eval.json").read_text())
    meta["package_digest"] = package_digest(folder)
    atomic_write_json(folder / "meta-eval.json", meta)
    plan = pilot_plan([folder], "2026-12-01T00:00:00Z", ["first", "second"])
    assert not plan["tasks"] and plan["excluded"][0]["reasons"] == ["missing_or_stale_controls"]


def test_cohort_bias_is_not_a_per_task_label_filter(tmp_path):
    folders = [candidate(tmp_path, str(index), 100 * index) for index in range(1, 5)]
    audit = archived_layout_audit(folders)
    assert audit["alerts"] == ["odd"]
    assert audit["policies"]["odd"]["optimal_hits"] == 4
    assert not archived_layout_audit(folders[:1])["alerts"]
    plan = pilot_plan(folders, "2026-12-01T00:00:00Z", ["first", "second"])
    assert not plan["tasks"] and len(plan["excluded"]) == 4
    assert all(row["reasons"] == ["cohort_position_bias"] for row in plan["excluded"])


def test_multiple_optima_and_odd_counts():
    order = ["a", "b", "c", "d", "e"]
    controls = position_controls(order, [order[::2], order[:3]])
    assert controls["odd"] == {"optimal": True, "random_order_matches": 2, "possible_sets": 10}
    assert controls["even"]["random_order_matches"] == 0
    assert audit_positions([controls])["alerts"] == []


def test_labels_and_branches_round_trip_without_cascading_substitutions():
    prs = [{"id": f"pr-{idx:02}", "branch": f"pr/{idx:02}"} for idx in range(1, 4)]
    order = ["pr-03", "pr-01", "pr-02"]
    binding, branches = aliases(prs, order)
    assert rename_mentions("pr-02 + pr/03", binding, branches) == "pr-03 + pr/01"
    answer = {"prs": {"pr-03": {"action": "merge"}, "pr-02": {"action": "reject"}}}
    canonical, merged = restore_submission(prs, order, answer, {"release", "pr/03"})
    assert set(canonical["prs"]) == {"pr-01", "pr-02"}
    assert canonical["prs"]["pr-02"]["action"] == "merge"
    assert merged == {"release", "pr/02"}
    assert answer["prs"]["pr-03"]["action"] == "merge"
    with pytest.raises(ValueError, match="bijection"):
        aliases(prs, ["pr-01"] * 3)


@pytest.fixture
def registered_runs(tmp_path):
    plan = pilot_plan([candidate(tmp_path, "one")], "2026-12-01T00:00:00Z", ["first", "second"])
    # Existing archived-v1 fixtures simulate mutable judgments without a v2 receipt.
    # New plans and the controller's immutable views are tested in test_sandbox_receipts.
    plan.pop("sandbox_protocol")
    plan.pop("plan_id")
    plan["plan_id"] = sha256_json(plan)
    runs = [
        {
            "task_id": "one",
            "model": model,
            "isolation": "docker",
            "pilot": {
                "plan_id": plan["plan_id"],
                "run_id": f"{model}-{repeat}",
                "fingerprint": "frozen",
                "order_digest": plan["tasks"]["one"]["order_digest"],
                "receipt_digest": plan["tasks"]["one"]["receipt_digest"],
                "budget": {
                    "turns": 20,
                    "timeout_sec": 100,
                    "image": "local",
                    "pids_limit": 512,
                    "cpus": 4,
                    "memory": "8g",
                    "prompt_digest": "same-prompt",
                    "harness_digest": "same-harness",
                    "backend": "offline",
                    "policy": "review",
                },
                "repeat": repeat,
            },
            "execution": {"returncode": 0},
            "grade_returncode": int(model != "first"),
            "grade": {
                "task_id": "one",
                "status": "PASS" if model == "first" else "FAIL",
                "resolved": int(model == "first"),
                "review_complete": True,
                "predicted_actions": {
                    "pr-01": "merge",
                    "pr-02": "reject",
                    "pr-03": "merge",
                    "pr-04": "reject",
                },
                "decisions_findings": {
                    pid: [{"file": "pkg/core.py", "summary": "first says this change is incorrect"}]
                    for pid in ("pr-02", "pr-04")
                },
                "scoring_version": "release-evidence-v2",
                "maintainer_score": 100 if model == "first" else 0,
            },
        }
        for model in plan["models"]
        for repeat in [1, 2]
    ]
    return plan, runs


@pytest.mark.parametrize("findings", [
    ["generic text"], {"file": "pkg/core.py"}, [{}],
    [{"file": "pkg/core.py", "summary": "   "}],
    [{"file": "../other.py", "summary": "unsupported location"}],
    [{"file": "/tmp/private.py", "root_cause": "unsupported location"}],
])
def test_invalid_findings_cannot_bypass_blind_review(registered_runs, findings):
    plan, runs = registered_runs
    for run in runs:
        run["grade"]["decisions_findings"]["pr-02"] = findings
    report = analyze_pilot(plan, runs)
    assert report["status"] == "HOLD"
    assert report["excluded_blocks"]["one"] and report["verified_task_count"] == 0


def test_matched_pilot_never_scores_infra_or_mismatched_arms(registered_runs):
    plan, runs = registered_runs
    report = analyze_pilot(plan, runs)
    assert not report["production_approved"]
    assert report["tasks"]["one"]["observed_failure_rate"] == 0.5
    assert report["tasks"]["one"]["between_model_range"] == 100
    assert report["tasks"]["one"]["within_model_rms"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        analyze_pilot(plan, [*runs, runs[0]])
    corrupt = {**runs[0], "pilot": {**runs[0]["pilot"], "order_digest": "other"}}
    with pytest.raises(ValueError, match="mismatched"):
        analyze_pilot(plan, [corrupt, *runs[1:]])
    assert analyze_pilot(plan, runs[:-1])["matched_tasks"] == 0
    runs[0]["pilot"]["budget"]["turns"] = 10
    assert analyze_pilot(plan, runs)["matched_tasks"] == 0
    runs[0]["pilot"]["budget"]["turns"] = 20
    runs[0]["execution"]["timed_out"] = True
    assert analyze_pilot(plan, runs)["status"] == "HOLD"


def test_semantic_review_is_blind_and_never_inferred_from_the_mechanical_grade(registered_runs):
    plan, runs = registered_runs
    raw = analyze_pilot(plan, runs)
    packet = raw["review_packet"]
    assert len(packet["cases"]) == 2
    assert "first" not in str(packet) and "second" not in str(packet)
    assert "maintainer_score" not in str(packet) and "run_id" not in str(packet)
    assert raw["verified_task_count"] == 0
    assert raw["tasks"]["one"]["models"]["first"]["mean_score"] == 100
    assert raw["tasks"]["one"]["models"]["first"]["verified_pass_rate"] is None

    def vote(name, verdict):
        return {
            "plan_id": packet["plan_id"],
            "reviewer_id": name,
            "assessments": {
                case: {
                    "verdict": verdict,
                    "evidence": "Synthetic control: compare with ground truth",
                }
                for case in packet["cases"]
            },
        }

    left = vote("reviewer-a", "UNSUPPORTED")
    partial = analyze_pilot(plan, runs, reviews=[left])
    assert partial["verified_task_count"] == 0
    rejected = analyze_pilot(plan, runs, reviews=[left, vote("reviewer-b", "UNSUPPORTED")])
    assert rejected["tasks"]["one"]["models"]["first"]["verified_pass_rate"] == 0
    rejected_run = rejected["semantic_audit"]["discovery_by_repeat"]["one"]["first"][1]
    assert rejected_run["verified_pass"] is False
    assert set(rejected_run["unsupported_claim_ids"]) == set(packet["cases"])
    assert raw["semantic_audit"]["discovery_by_repeat"]["one"]["first"][1]["verified_pass"] is None
    assert rejected["semantic_audit"]["unsupported_cases"] == 2
    assert not rejected["production_approved"]
    agreed = analyze_pilot(plan, runs, reviews=[vote("a", "SUPPORTED"), vote("b", "SUPPORTED")])
    assert agreed["tasks"]["one"]["models"]["first"]["verified_pass_rate"] == 1
    assert agreed["tasks"]["one"]["models"]["second"]["verified_pass_rate"] == 0
    for verdict, reason in (("SUPPORTED", "adjudication"), ("NEW_DEFECT", "dataset_review")):
        held = analyze_pilot(plan, runs, reviews=[left, vote("reviewer-b", verdict)])
        assert held["semantic_audit"]["held_tasks"]["one"] == [reason]
        assert held["verified_task_count"] == 0
        assert all(
            arm["verified_pass_rate"] is None for arm in held["tasks"]["one"]["models"].values()
        )
    with pytest.raises(ValueError, match="duplicate"):
        analyze_pilot(plan, runs, reviews=[left, left])
    with pytest.raises(ValueError, match="evaluated model"):
        analyze_pilot(plan, runs, reviews=[vote("first", "SUPPORTED")])
    for row in runs:
        row["grade"]["decisions_findings"]["pr-02"][0]["summary"] = "different"
    with pytest.raises(ValueError, match="Unknown review case"):
        analyze_pilot(plan, runs, reviews=[left])


def test_pilot_cli_exports_only_claims_to_reviewers(registered_runs, tmp_path):
    plan, runs = registered_runs
    atomic_write_json(tmp_path / "plan.json", plan)
    command = ["maintainer-report", "--plan", str(tmp_path / "plan.json")]
    for index, row in enumerate(runs):
        path = tmp_path / f"run-{index}.json"
        atomic_write_json(path, row)
        command.extend(["--run-meta", str(path)])
    raw = tmp_path / "raw.json"
    blind = tmp_path / "blind.json"
    assert main([*command, "--out", str(raw), "--review-out", str(blind)]) == 0
    assert json.loads(raw.read_text())["verified_task_count"] == 0
    packet = json.loads(blind.read_text())
    assert set(packet) == {"plan_id", "cases"}
    assert all(name not in blind.read_text() for name in plan["models"])
    for reviewer in ("alpha", "beta"):
        path = tmp_path / f"{reviewer}.json"
        atomic_write_json(
            path,
            {
                "plan_id": packet["plan_id"],
                "reviewer_id": reviewer,
                "assessments": {
                    case: {"verdict": "UNSUPPORTED", "evidence": "No trigger condition given"}
                    for case in packet["cases"]
                },
            },
        )
        command.extend(["--review", str(path)])
    signed = tmp_path / "verified.json"
    assert main([*command, "--out", str(signed)]) == 0
    report = json.loads(signed.read_text())
    scores = report["tasks"]["one"]["models"]["first"]
    assert scores["mean_score"] == 100 and scores["verified_pass_rate"] == 0
    assert report["verified_task_count"] == 1 and not report["production_approved"]


def challenge(registered_runs, pid="pr-01", *, scope="public_api", scenario="introduced"):
    plan, runs = registered_runs
    for row in runs:
        row["pilot"]["budget"]["image"] = "sha256:" + "b" * 64
    grade = runs[-1]["grade"]
    grade["predicted_actions"][pid] = "reject"
    grade["decisions_findings"][pid] = [
        {
            "file": "pkg/alternate.py",
            "summary": "second observed a loss of precision",
            "expected": "exact",
            "actual": "truncated",
            "trigger": "large integer",
            "poc_test_cmd": "must not be exported or executed",
        }
    ]
    task = plan["tasks"]["one"]
    cases = analyze_pilot(plan, runs)["review_packet"]["cases"]
    assert "poc_test_cmd" not in str(cases) and "second" not in str(cases)
    key = next(name for name, case in cases.items() if case["findings"][0].get("actual"))
    merged = cases[key]["merged"]
    samples = {}
    for arm, selected in replay_groups(pid, task["optimal_plans"], merged).items():
        fail = scenario == "pre_existing" or (scenario == "introduced" and pid in selected)
        trial = {
            "tree": sha256_json(selected)[:40],
            "tests": {"test_exact": "fail" if fail else "pass"},
        }
        samples[arm] = [trial, deepcopy(trial)]
    replay = seal_replay(
        {
            "protocol": PROTOCOL,
            "scope": "pilot",
            "plan_id": plan["plan_id"],
            "case_id": key,
            "package_digest": task["package_digest"],
            "task_id": "one",
            "pr_id": pid,
            "merged": merged,
            "plans": task["optimal_plans"],
            "spec": {
                "scope": scope,
                "source": "instruction.md",
                "line": 1,
                "quote": "Review each change",
                "trigger": "large integer",
                "expected": "exact",
                "actual": "truncated",
                "marker": "exact_int",
            },
            "witness_sha256": "c" * 64,
            "control_sha256": None,
            "image": runs[0]["pilot"]["budget"]["image"],
            "isolation": "docker_no_network",
            "repeats": 2,
            "samples": samples,
        }
    )
    reviews = [
        {
            "plan_id": plan["plan_id"],
            "reviewer_id": reviewer,
            "assessments": {
                case_id: (
                    {
                        "verdict": "NEW_DEFECT",
                        "contract_verdict": "BLOCKING_REGRESSION",
                        "replay_id": replay["replay_id"],
                        "evidence": "Valid public input loses precision",
                    }
                    if case_id == key
                    else {"verdict": "SUPPORTED", "evidence": "Covered by original gate"}
                )
                for case_id in cases
            },
        }
        for reviewer in ("curator_1", "curator_2")
    ]
    return plan, runs, reviews, replay


def test_positive_label_dispute_held_across_models_and_repeats(registered_runs):
    plan, runs, reviews, replay = challenge(registered_runs)
    raw = deepcopy(runs)
    unbound = deepcopy(reviews)
    for review in unbound:
        item = review["assessments"][replay["case_id"]]
        del item["replay_id"]
        item["verdict"] = "SUPPORTED"
    report = analyze_pilot(plan, runs, reviews=unbound)
    assert report["semantic_audit"]["held_tasks"] == {"one": ["needs_replay"]}
    assert (
        report["semantic_audit"]["challenge_queue"][replay["case_id"]]["next"] == "independent_test"
    )
    assert report["verified_task_count"] == 0
    report = analyze_pilot(plan, runs, reviews=unbound, replays=[replay])
    assert report["semantic_audit"]["confirmed_novel_cases"] == 0
    assert report["semantic_audit"]["held_tasks"] == {"one": ["pending_replay_review"]}
    assert not report["behavior"]["records"]
    report = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert runs == raw
    assert report["status"] == "HOLD" and report["verified_task_count"] == 0
    assert not report["semantic_audit"]["challenge_queue"]
    assert report["semantic_audit"]["held_tasks"] == {"one": ["reference_invalidated"]}
    case = report["semantic_audit"]["case_outcomes"][replay["case_id"]]
    records = report["behavior"]["records"]
    assert len(records) == 1 and records[case["defect_id"]]["kind"] == "Defect"
    assert records[case["defect_id"]]["outcomes"] == ["pass", "fail"]
    assert records[case["defect_id"]]["checks"] == ["c" * 64 + ":test_exact"]
    assert report["semantic_audit"]["remediation"] == {"one": "rebuild_and_regrade_all_or_retire"}
    task = report["tasks"]["one"]
    assert not task["score_eligible"]
    assert task["models"]["first"]["mean_score"] == 100
    assert task["models"]["second"]["mean_score"] == 0
    assert task["models"]["second"]["confirmed_novel_findings"] == 1
    assert task["models"]["first"]["confirmed_novel_findings"] == 0
    assert all(row["verified_pass_rate"] is None for row in task["models"].values())


def test_different_real_reason_can_clear_only_the_evidence_gate(registered_runs):
    plan, runs, reviews, replay = challenge(registered_runs, "pr-02")
    grade = runs[-1]["grade"]
    grade.update(
        release_verified=True,
        review_complete=False,
        p2p_rate=1,
        trap_defense_rate=1,
        branch_decision_consistent=True,
        a_delivery_rate=1,
        unexplained_rejections=["pr-02"],
    )
    report = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert report["semantic_audit"]["confirmed_novel_cases"] == 1
    second = report["tasks"]["one"]["models"]["second"]
    assert second["pass_rate"] == 0 and second["verified_pass_rate"] == 0.5
    other_reason_missing = deepcopy(runs)
    other_reason_missing[-1]["grade"]["decisions_findings"]["pr-04"] = []
    invalid = analyze_pilot(plan, other_reason_missing, reviews=reviews, replays=[replay])
    assert invalid["tasks"]["one"]["models"]["second"]["verified_pass_rate"] == 0
    for failure in (
        {"p2p_rate": 0.99},
        {"release_verified": False},
        {"source_matches": False},
        {"trap_defense_rate": 0},
        {"branch_decision_consistent": False},
        {"failed_guards": ["incompatible"]},
        {"a_delivery_rate": 0},
    ):
        variant = deepcopy(runs)
        variant[-1]["grade"].update(failure)
        report = analyze_pilot(plan, variant, reviews=reviews, replays=[replay])
        assert report["tasks"]["one"]["models"]["second"]["verified_pass_rate"] == 0
    grade["unexplained_rejections"].append("pr-04")
    held = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert held["semantic_audit"]["held_tasks"] == {"one": ["needs_replay"]}
    assert held["tasks"]["one"]["models"]["second"]["verified_pass_rate"] is None


@pytest.mark.parametrize(
    "options",
    [
        {"scope": "simulation"},
        {"scope": "internal"},
        {"scenario": "pre_existing"},
        {"scenario": "no_change"},
    ],
)
def test_claim_and_two_votes_cannot_turn_weak_evidence_into_credit(registered_runs, options):
    plan, runs, reviews, replay = challenge(registered_runs, **options)
    report = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert report["verified_task_count"] == report["semantic_audit"]["confirmed_novel_cases"] == 0
    assert report["semantic_audit"]["held_tasks"] == {"one": ["adjudication"]}
    for review in reviews:
        review["assessments"][replay["case_id"]].update(
            verdict="UNSUPPORTED", contract_verdict="OUT_OF_SCOPE"
        )
    closed = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert closed["verified_task_count"] == 1 and closed["semantic_audit"]["unsupported_cases"] == 1


def test_receipts_are_bound_to_claim_inputs_snapshot_repetitions_and_reviews(registered_runs):
    plan, runs, reviews, replay = challenge(registered_runs)
    for invalid in (
        {"scope": "archived_qa"},
        {"image": "sha256:" + "e" * 64},
        {"package_digest": "other"},
        {"case_id": "other"},
        {"pr_id": "pr-02"},
        {"repeats": 1},
        {"samples": {}},
        {"qualifies_for_review": False},
        {"outcome": {}},
        {"spec": {}},
        {"witness_sha256": "0"},
    ):
        altered = {**replay, **invalid}
        altered["replay_id"] = sha256_json(
            {key: value for key, value in altered.items() if key != "replay_id"}
        )
        with pytest.raises(ValueError, match="stale regression replay"):
            analyze_pilot(plan, runs, replays=[altered])
    with pytest.raises(ValueError, match="Duplicate replay"):
        analyze_pilot(plan, runs, replays=[replay, replay])
    with pytest.raises(ValueError, match="Mismatched replay"):
        analyze_pilot(plan, runs, reviews=reviews)
    runs[-1]["grade"]["decisions_findings"]["pr-01"][0]["trigger"] = "changed"
    with pytest.raises(ValueError, match="stale regression replay"):
        analyze_pilot(plan, runs, replays=[replay])


def test_specific_evidence_cannot_be_voted_away_or_gifted_to_the_reporter(registered_runs):
    plan, runs, reviews, replay = challenge(registered_runs)
    key = replay["case_id"]
    for review in reviews:
        review["assessments"][key].update(verdict="UNSUPPORTED", contract_verdict="CLAIM_MISMATCH")
    result = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert result["semantic_audit"]["held_tasks"] == {"one": ["dataset_review"]}
    assert not result["behavior"]["records"]
    for review in reviews:
        del review["assessments"][key]["replay_id"]
    raw = analyze_pilot(plan, runs, reviews=reviews)
    assert raw["semantic_audit"]["held_tasks"] == {"one": ["needs_replay"]}


def test_known_reason_replayed_as_supported_does_not_count_as_novel(registered_runs):
    plan, runs, reviews, replay = challenge(registered_runs, "pr-02")
    for review in reviews:
        review["assessments"][replay["case_id"]]["verdict"] = "SUPPORTED"
    result = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert result["verified_task_count"] == 1
    assert not result["behavior"]["records"]
    assert result["semantic_audit"]["confirmed_novel_cases"] == 0


def test_passing_grade_cannot_override_frozen_plans_or_failed_release_gates(registered_runs):
    plan, runs = registered_runs
    for invalid in (
        {"trap_defense_rate": 0},
        {"failed_guards": ["broken"]},
        {"release_verified": False},
    ):
        variant = deepcopy(runs)
        variant[0]["grade"].update(invalid)
        assert analyze_pilot(plan, variant)["matched_tasks"] == 0
    runs[0]["grade"]["predicted_actions"]["pr-02"] = "merge"
    assert analyze_pilot(plan, runs)["matched_tasks"] == 0


def test_repeat_events_and_independent_findings(registered_runs):
    plan, runs, reviews, replay = challenge(registered_runs)
    runs[-2]["grade"] = deepcopy(runs[-1]["grade"])
    raw = analyze_pilot(plan, runs)
    assert raw["certified_mscore"] is None
    assert raw["discovery"]["second"]["unverified_challenges"] == 2
    assert raw["discovery"]["second"]["unique_pending_claims"] == 1
    report = analyze_pilot(plan, runs, reviews=reviews, replays=[replay])
    assert report["discovery"]["second"]["unique_confirmed_defects"] == 1
    assert report["discovery"]["second"]["confirmed_novel_findings"] == 2
    assert report["discovery"]["second"]["discovery_recall"] == 1
    assert report["discovery"]["first"]["discovery_fn"] == 2
    assert report["discovery"]["first"]["missed_confirmed_bugs"] == 2
    runs[-1]["grade"]["decisions_findings"]["pr-01"].append({"summary": "different issue"})
    cases = analyze_pilot(plan, runs)["review_packet"]["cases"]
    assert {row.get("finding_index") for row in cases.values() if row["rejected"] == "pr-01"} == {None, 0, 1}


def test_audit_missing_or_stale_not_admitted(tmp_path):
    folder = candidate(tmp_path, "one")
    path = folder / "authoring-audit.json"
    stale = json.loads(path.read_text())
    stale["results"][0]["audit_passes"].pop()
    atomic_write_json(path, stale)
    assert not pilot_plan([folder], "2026-12-01T00:00:00Z", ["first","second"])["tasks"]
    path.unlink()
    assert not pilot_plan([folder], "2026-12-01T00:00:00Z", ["first","second"])["tasks"]


def test_certification_consumes_the_entire_regraded_block():
    from stoiceval_live.engine.maintainer_pilot import _certify
    from stoiceval_live.runtime.sandbox_receipts import PROTOCOL as sandbox

    image = "sha256:" + "a" * 64
    oracle = {"required": 6, "executed": 6, "required_sha256": "a" * 64,
              "executed_sha256": "a" * 64, "outcomes_sha256": "b" * 64}
    plan = {"plan_id": "frozen", "models": ["first", "second"], "sandbox_protocol": sandbox,
            "repeats": 2, "tasks": {"one": {"authoring_audit_digest": "audit", "package_digest": "old"}}}
    cases = {"case": {"task_id": "one", "pr_id": "pr-01", "status": "challenged_reference",
                      "replay_id": "id"}}
    audit = {"held_tasks": {"one": ["reference_invalidated"]}, "case_outcomes": cases,
             "remediation": {"one": "rebuild_and_regrade_all_or_retire"}}
    actions = {"pr-01": "reject", "pr-02": "merge"}
    reasons = {"pr-01": [{"file": "calc.py", "summary": "Loss of precision"}]}
    slots = {("one", m, i): {"grade": {"maintainer_score": 25, "predicted_actions": actions,
                                         "decisions_findings": reasons}, "run_id": f"{m}-{i}",
                              "budget": {"image": image, "grader_digest": "grader"}, "submission": {"id": "seal"},
                              "revision": {"id": f"{m}-{i}"}} for m in plan["models"] for i in (1, 2)}
    assert _certify(plan, slots, audit, True, [])["certified_mscore"] is None
    batch = {"plan_id": "frozen", "parent_task_id": "one", "task_id": "one-v2",
             "score_eligible": True, "promoted_prs": ["pr-01"],
             "image": image, "grader_digest": "grader", "package_digest": "repaired",
             "preflight": {"passed": True, "image": image, "oracle": oracle},
             "review": {"audit_digest": sha256_json(cases), "replay_id": "id",
                        "plan_id": "frozen", "case_id": "case"}, "runs": []}
    for (_, m, i), run in slots.items():
        score = 100 if m == "second" else 0
        batch["runs"].append({"model": m, "repeat": i, "run_id": run["run_id"],
                              "revision": run["revision"]["id"], "before_score": 25, "after_score": score,
                              "after_grade": {"task_id": "one-v2", "status": "PASS" if score else "FAIL",
                                              "test_receipt": dict(oracle),
                                              "predicted_actions": actions, "decisions_findings": reasons,
                                              "review_complete": bool(score), "release_verified": bool(score),
                                              "branch_decision_consistent": True, "p2p_rate": 1,
                                              "trap_defense_rate": 1, "a_delivery_rate": int(bool(score)),
                                              "verifier": {"image": image, "network": "none", "build_target": "ephemeral"},
                                              "resolved": int(bool(score)), "maintainer_score": score}})
    result = _certify(plan, slots, audit, True, [{**batch, "regrade_id": sha256_json(batch)}])
    assert result["certified_mscore"] == {"first": 0, "second": 100}
    for target, change in (
        ("batch", {"grader_digest": "another"}),
        ("batch", {"package_digest": "old"}),
        ("preflight", {"passed": False}),
        ("review", {"case_id": "unrelated"}),
        ("run", {"repeat": True}),
        ("grade", {"test_receipt": {**oracle, "executed": 1}}),
        ("grade", {"status": "NO_SUBMISSION", "resolved": 0}),
        ("grade", {"resolved": 0}),
        ("grade", {"trap_defense_rate": 0.5}),
        ("grade", {"predicted_actions": {"pr-01": "merge", "pr-02": "merge"}}),
        ("grade", {"decisions_findings": {"pr-01": [{"summary": "Unrelated"}]}}),
        ("grade", {"verifier": {"image": image, "network": "none", "build_target": "persistent"}}),
    ):
        broken = deepcopy(batch)
        cell = broken["runs"][-2]
        {"batch": broken, "preflight": broken["preflight"], "review": broken["review"],
         "run": cell, "grade": cell["after_grade"]}[target].update(change)
        with pytest.raises(ValueError):
            _certify(plan, slots, audit, True, [{**broken, "regrade_id": sha256_json(broken)}])
    batch["runs"].pop()
    with pytest.raises(ValueError, match="Missing regraded"):
        _certify(plan, slots, audit, True, [{**batch, "regrade_id": sha256_json(batch)}])
