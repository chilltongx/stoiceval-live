"""Receipt and cross-run controls, exercised without a network or a model."""

from copy import deepcopy
import shutil
import json

import pytest

from stoiceval_live.engine.maintainer_pilot import analyze_pilot
from stoiceval_live.runtime import sandbox_receipts as sr
from stoiceval_live.utils import sha256_json


def record(root, *, model="a", repeat=1, timeout=False, submitted=True):
    root.mkdir()
    image = "sha256:" + "a" * 64
    budget = {
        "image": image,
        "turns": 12,
        "timeout_sec": 30,
        "policy": "review",
        "backend": "tool-loop",
        "cpus": "2",
        "memory": "4g",
        "pids_limit": 512,
        "prompt_digest": "fixed",
        "harness_digest": "same",
        "grader_digest": "same",
        "memory_policy": "blind",
    }
    execution = {
        "returncode": -1 if timeout else 0,
        "timed_out": timeout,
        "stop_reason": "timeout" if timeout else "completed",
    }
    measured = {
        "required": 4,
        "executed": 4,
        "required_sha256": "a" * 64,
        "executed_sha256": "b" * 64,
        "outcomes_sha256": "c" * 64,
    }
    preflight = {"passed": True, "image": image, "oracle": measured}
    seal = None
    if submitted:
        stage = root / "grading"
        stage.mkdir()
        for name in sr.ARTIFACTS:
            (stage / name).write_text("{}")
        seal = {"elapsed_ns": 1234, "source": "live", "files": sr.artifact_hashes(stage)}
        seal["id"] = sr.digest(seal)
        frozen = root / "submissions" / seal["id"]
        shutil.copytree(stage, frozen)
        sr.write(frozen / "seal.json", seal)
    grade = {
        "task_id": "demo",
        "status": "PASS" if submitted else "NO_SUBMISSION",
        "resolved": int(submitted),
        "maintainer_score": 100 if submitted else 0,
        "test_receipt": measured,
        "review_complete": submitted,
        "release_verified": submitted,
        "branch_decision_consistent": submitted,
        "p2p_rate": 1,
        "trap_defense_rate": 1,
        "a_delivery_rate": int(submitted),
        "scoring_version": "release-evidence-v2",
        "predicted_actions": {"pr-01": "merge"} if submitted else {},
        "verifier": {"image": image, "network": "none", "build_target": "ephemeral"},
    }
    return {
        "run_id": f"{model}-{repeat}",
        "task_id": "demo",
        "model": model,
        "isolation": "docker",
        "grade_returncode": int(not submitted),
        "budget": budget,
        "execution": execution,
        "submission": seal,
        "preflight": preflight,
        "grade": grade,
        "package_digest": "input",
        "grader_digest": "same",
    }


@pytest.mark.parametrize(
    "timed,submitted,eligible,delivered",
    [
        (True, True, False, True),
        (True, False, False, False),
        (False, False, True, False),
        (False, True, True, True),
    ],
)
def test_outcomes_are_not_collapsed(tmp_path, timed, submitted, eligible, delivered):
    root = tmp_path / "trial"
    data = record(root, timeout=timed, submitted=submitted)
    saved = sr.publish(root, data, reason="initial")
    assert sr.load_run(root / "run_meta.json") == saved
    assert saved["outcome"]["strict_eligible"] is eligible
    assert saved["outcome"]["deadline_delivery"] is delivered
    assert not saved["outcome"]["infra_error"]


def test_failed_preflight_cannot_receive_ability_grade(tmp_path):
    root = tmp_path / "trial"
    data = record(root)
    data["preflight"]["passed"] = False
    with pytest.raises(ValueError, match="preflight"):
        sr.publish(root, data, reason="initial")
    data.update(grade={"status": "NOT_EVALUATED"}, grade_returncode=2, execution={})
    saved = sr.publish(root, data, reason="failed")
    assert saved["outcome"]["infra_error"] and saved["outcome"]["deadline_delivery"] is None


def test_late_submission_and_changed_test_set_rejected(tmp_path):
    root = tmp_path / "trial"
    data = record(root)
    data["submission"]["elapsed_ns"] = 31 * 10**9
    data["submission"].pop("id")
    data["submission"]["id"] = sr.digest(data["submission"])
    with pytest.raises(ValueError, match="late"):
        sr.publish(root, data, reason="initial")
    another = tmp_path / "other"
    data = record(another)
    data["grade"]["test_receipt"] = {
        **data["grade"]["test_receipt"],
        "executed_sha256": "different",
    }
    with pytest.raises(ValueError, match="preflight"):
        sr.publish(another, data, reason="initial")


@pytest.mark.parametrize(
    "target", ["grade.json", "run_meta.json", "revisions/0001.json", "grading/decisions.json"]
)
def test_revision_rollback_or_inconsistent_view_is_not_silent(tmp_path, target):
    root = tmp_path / "trial"
    first = sr.publish(root, record(root), reason="initial")
    second = deepcopy(first)
    second["grade"].update(status="FAIL", resolved=0, maintainer_score=0)
    second["grade_returncode"] = 1
    saved = sr.publish(root, second, previous=first, reason="controlled regrade")
    assert sr.load_run(root / "run_meta.json") == saved
    assert saved["revision"]["previous"] == first["revision"]["id"]
    assert sr.read(root / "revisions/0001.json") == first
    assert sr.read(root / "grade.json")["maintainer_score"] == 0
    with pytest.raises(ValueError):
        sr.publish(root, second, previous=first, reason="stale")
    file = root / target
    file.write_text(json.dumps({**sr.read(file), "changed": True}))
    with pytest.raises(ValueError):
        sr.load_run(root / "run_meta.json")


@pytest.mark.parametrize(
    "change",
    [
        {"executed": 3},
        {"executed": -1},
        {"required": True},
        {"required": 5},
        {"counts": {"passed": 1, "failed": 0, "errored": 0, "skipped": 0}},
    ],
)
def test_result_counts_must_match_sealed_oracle(tmp_path, change):
    root = tmp_path / "trial"
    data = record(root)
    data["grade"]["test_receipt"] = {**data["grade"]["test_receipt"], **change}
    with pytest.raises(ValueError, match="preflight"):
        sr.publish(root, data, reason="initial")


def test_certified_delivery_cannot_stand_in_for_supported_reasons(tmp_path):
    task = {
        "fingerprint": "fp",
        "receipt_digest": "m",
        "order_digest": "o",
        "package_digest": "input",
        "release_mode": "independent",
        "repo": "org/repo",
        "optimal_plans": [["pr-01"]],
        "pr_ids": ["pr-01", "pr-02"],
        "authoring_audit_digest": "test-audit",
    }
    plan = {
        "sandbox_protocol": sr.PROTOCOL,
        "tasks": {"demo": task},
        "models": ["alpha", "beta"],
        "repeats": 2,
    }
    plan["plan_id"] = sha256_json(plan)
    runs = []
    for model in plan["models"]:
        for repeat in (1, 2):
            root = tmp_path / f"{model}-{repeat}"
            data = record(root, model=model, repeat=repeat)
            data["pilot"] = {
                "fingerprint": "fp",
                "receipt_digest": "m",
                "order_digest": "o",
                "repeat": repeat,
                "plan_id": plan["plan_id"],
                "run_id": data["run_id"],
                "budget": data["budget"],
                "package_digest": "input",
            }
            data["grade"]["predicted_actions"]["pr-02"] = "reject"
            data["grade"]["decisions_findings"] = {
                "pr-02": [
                    {
                        "file": "calc.py",
                        "summary": "Possible problem"
                        if model == "alpha"
                        else "Empty input returns None",
                    }
                ]
            }
            runs.append(sr.publish(root, data, reason="initial"))
    raw = analyze_pilot(plan, runs)
    assert raw["verified_pass_rate"] is None and raw["certified_mscore"] is None
    cases = raw["review_packet"]["cases"]
    assert len(cases) == 2
    reviews = [
        {
            "plan_id": plan["plan_id"],
            "reviewer_id": reviewer,
            "assessments": {
                key: {
                    "verdict": "UNSUPPORTED" if "Possible" in str(case) else "SUPPORTED",
                    "evidence": "Compare with the documented empty input contract",
                }
                for key, case in cases.items()
            },
        }
        for reviewer in ("one", "two")
    ]
    result = analyze_pilot(plan, runs, reviews=reviews)
    assert result["certified_mscore"] == result["raw_mscore"] == {"alpha": 100, "beta": 100}
    assert "certified_mscore" in result["mechanical_metrics"]
    assert result["verified_pass_rate"] == {"alpha": 0, "beta": 1}
    assert result["semantic_audit"]["review_agreement"]["unanimous_cases"] == 2
    assert not result["production_approved"]
    reviews[1]["assessments"][next(iter(cases))]["verdict"] = "UNCERTAIN"
    disputed = analyze_pilot(plan, runs, reviews=reviews)
    assert disputed["verified_pass_rate"] is None and disputed["certified_mscore"] is None
    assert disputed["semantic_audit"]["review_agreement"]["unanimous_cases"] == 1


@pytest.mark.parametrize("missing", [False, True])
def test_registered_pilot_requires_matching_receipts(tmp_path, missing):
    task = {
        "fingerprint": "fp",
        "receipt_digest": "m",
        "order_digest": "o",
        "package_digest": "input",
        "release_mode": "independent",
        "repo": "org/repo",
        "optimal_plans": [["pr-01"]],
        "pr_ids": ["pr-01"],
    }
    plan = {
        "sandbox_protocol": sr.PROTOCOL,
        "tasks": {"demo": task},
        "models": ["a", "b"],
        "repeats": 2,
    }
    plan["plan_id"] = sha256_json(plan)
    runs = []
    for model in ("a", "b"):
        for rep in (1, 2):
            root = tmp_path / f"{model}-{rep}"
            data = record(root, model=model, repeat=rep, submitted=not missing)
            if missing:
                # The real maintainer runner emits no test, action or scoring fields if no work was handed in.
                data["grade"] = {"task_id": "demo", "status": "NO_SUBMISSION",
                                 "resolved": 0, "maintainer_score": 0.0, "decisions_present": False}
            data["pilot"] = {
                "fingerprint": "fp",
                "receipt_digest": "m",
                "order_digest": "o",
                "repeat": rep,
                "plan_id": plan["plan_id"],
                "run_id": data["run_id"],
                "budget": data["budget"],
                "package_digest": "input",
            }
            runs.append(sr.publish(root, data, reason="initial"))
    result = analyze_pilot(plan, runs)
    assert result["matched_tasks"] == 1
    if missing:
        assert result["raw_mscore"] == {"a": 0, "b": 0}
        assert result["execution_counts"]["a"]["submitted"] == 0
        assert result["execution_counts"]["a"]["infra_error"] == 0
        return
    broken = deepcopy(runs)
    del broken[0]["sandbox_protocol"]
    assert analyze_pilot(plan, broken)["status"] == "HOLD"
    broken = deepcopy(runs)
    broken[0]["grade"]["maintainer_score"] = 99
    assert analyze_pilot(plan, broken)["status"] == "HOLD"
    for field in ("release_verified", "branch_decision_consistent", "p2p_rate",
                  "trap_defense_rate", "a_delivery_rate"):
        missing_proof = deepcopy(runs)
        entry = missing_proof[0]
        del entry["grade"][field]
        del entry["revision"]["id"]
        entry["revision"]["id"] = sr.digest(entry)
        assert analyze_pilot(plan, missing_proof)["status"] == "HOLD"
    changed = deepcopy(runs)
    row = changed[1]
    row["preflight"]["oracle"] = {**row["preflight"]["oracle"], "outcomes_sha256": "d" * 64}
    del row["revision"]["id"]
    row["revision"]["id"] = sr.digest(row)
    assert (
        "inconsistent_reference_results" in analyze_pilot(plan, changed)["excluded_blocks"]["demo"]
    )


def test_review_memory_selection_is_frozen_across_tasks_and_has_no_raw_evidence(tmp_path):
    from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
    from stoiceval_live.memory.review_rules import freeze_review_guidance, guidance_text

    tasks = []
    for number in (1, 2):
        folder = tmp_path / f"t{number}"
        sr.write(
            folder / "ground_truth.json",
            {
                "repo": "org/lib",
                "pr_number": number,
                "context_cutoff_ts": "2026-12-06T08:00:00+08:00",
            },
        )
        tasks.append({"task_id": folder.name, "package_dir": str(folder)})
    store = PitfallMemoryStore(tmp_path / "curation")
    fact = {
        "kind": "review_curation_feedback",
        "repo": "org/lib",
        "topic": "label-from-nit",
        "statement": "PRIVATE_ANSWER",
        "source_pr": 3,
        "source_task_id": "t3",
        "recorded_at": "2026-12-04T16:00:00Z",
        "source_snapshot_ts": "2026-12-03T00:00:00Z",
        "promoted_at": "2026-12-05T10:00:00Z",
        "status": "active",
    }
    all_facts = {
        "eligible": fact,
        "paired": {**fact, "topic": "context-leakage", "source_pr": 2},
        "late": {**fact, "topic": "label-from-nit", "promoted_at": "2026-12-06T00:00:00Z"},
        "unknown": {**fact, "topic": "env-unrunnable", "source_snapshot_ts": None},
    }

    def save():
        sr.write(
            store.snapshot_path,
            {"track": "authoring", "facts": all_facts, "snapshot_hash": sha256_json(all_facts)},
        )

    save()
    binding, selected = freeze_review_guidance(store, tmp_path, tasks)
    assert selected == {"t1": ["label-from-nit"], "t2": ["label-from-nit"]}
    assert "PRIVATE_ANSWER" not in guidance_text(selected["t1"])
    del all_facts["eligible"]
    save()
    assert selected["t1"] == ["label-from-nit"]
    other, updated = freeze_review_guidance(store, tmp_path, tasks)
    assert other != binding and not any(updated.values())
    assert freeze_review_guidance(None, tmp_path, tasks) == (None, {})


def test_preexisting_ruff_style_conflict_cannot_be_loaded_as_authoritative(tmp_path):
    row = {"grade": {"status": "FAIL", "maintainer_score": 0}}
    sr.write(tmp_path / "run_meta.json", row)
    sr.write(tmp_path / "grade.json", {"status": "PASS", "maintainer_score": 100})
    with pytest.raises(ValueError, match="Conflicting historical"):
        sr.load_run(tmp_path / "run_meta.json")
    assert sr.read(tmp_path / "run_meta.json") == row


def test_audit_cli_keeps_historical_unknowns_and_duplicate_ids_separate(tmp_path):
    from stoiceval_live.cli import main

    folder = tmp_path / "trial"
    sr.publish(folder, record(folder), reason="initial")
    path = folder / "run_meta.json"
    old = tmp_path / "old.json"
    sr.write(old, {"task_id": "archive", "model": "b"})
    out = tmp_path / "check.json"
    assert main(["sandbox-audit", "--run-meta", str(path), "--out", str(out)]) == 0
    assert sr.read(out)["status"] == "PASS"
    result = sr.audit_files([path, path, old, tmp_path / "missing.json"])
    assert result["counts"] == {
        "verified": 1,
        "invalid": 2,
        "excluded": 0,
        "historical_unverified": 1,
    }
    assert result["status"] == "HOLD"
