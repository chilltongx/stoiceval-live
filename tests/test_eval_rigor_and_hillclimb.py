"""Tests for noise floor, baseline diagnostics, memory temporal gate, and cost hillclimbing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stoiceval_live.cli import _build_parser, main
from stoiceval_live.engine.cost_hillclimb import (
    ReviewAgentConfig,
    analyze_cost_pareto,
    compute_pareto_frontier,
    estimate_usage_cost_usd,
    generate_cheaper_neighbors,
    load_ledger,
    load_pricing_table,
    run_cost_hillclimb,
)
from stoiceval_live.engine.memory_gate import (
    evaluate_memory_promotion,
    split_packages_temporally,
)
from stoiceval_live.engine.review_compare import (
    compare_review_reports,
    compute_hierarchical_bootstrap_stats,
    render_comparison_markdown,
)
from stoiceval_live.engine.review_diagnostics import (
    compute_noise_floor,
    diagnose_review_reports,
    render_diagnostics_markdown,
    render_noise_floor_markdown,
)
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore, check_pitfall_hygiene
from stoiceval_live.utils import atomic_write_json


def _task_row(
    task_id: str,
    *,
    gt_label: str = "request_changes",
    decision: str = "request_changes",
    norm_score: float = 100.0,
    dec_score: float = 1.0,
    loc_score: float = 0.5,
    poc_verified: bool = False,
    prompt_tokens: int = 1000,
    completion_tokens: int = 200,
    seconds: float = 2.0,
    status: str = "ok",
) -> dict:
    return {
        "task_id": task_id,
        "status": status,
        "poc_verified": poc_verified,
        "poc_detail": {"verified": poc_verified} if poc_verified else None,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "seconds": seconds,
        "grade": {
            "task_id": task_id,
            "ground_truth_label": gt_label,
            "predicted_decision": decision,
            "decision_score": dec_score,
            "localization_score": loc_score,
            "poc_bonus": 0.3 if poc_verified else 0.0,
            "false_positive_penalty": -0.5 if (gt_label == "merge_ready" and decision != "merge_ready") else 0.0,
            "total_score": round(norm_score / 100.0, 4),
            "max_score": 1.0,
            "normalized_score": norm_score,
            "poc_verified": poc_verified,
        },
    }


def _make_report(
    tasks: list[dict],
    *,
    model: str = "gpt-4.1",
    mode: str = "multi-agent",
    effort: str = "medium",
    depth: str = "auto",
) -> dict:
    return {
        "mode": mode,
        "model": model,
        "reasoning_effort": effort,
        "review_depth": depth,
        "tasks": tasks,
    }


# --------------------------------------------------------------------------- 1. Noise floor & 2-level bootstrap
def test_noise_floor_mde_flip_rate_and_gate() -> None:
    r1 = _make_report([
        _task_row("t1", gt_label="merge_ready", decision="merge_ready", norm_score=100.0),
        _task_row("t2", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0),
        _task_row("t3", gt_label="request_changes", decision="request_changes", norm_score=100.0),
    ])
    r2 = _make_report([
        _task_row("t1", gt_label="merge_ready", decision="request_changes", dec_score=0.0, norm_score=-50.0),
        _task_row("t2", gt_label="request_changes", decision="request_changes", norm_score=100.0),
        _task_row("t3", gt_label="request_changes", decision="request_changes", norm_score=100.0),
    ])
    r3 = _make_report([
        _task_row("t1", gt_label="merge_ready", decision="merge_ready", norm_score=100.0),
        _task_row("t2", gt_label="request_changes", decision="request_changes", norm_score=100.0),
        _task_row("t3", gt_label="request_changes", decision="request_changes", norm_score=100.0),
    ])

    too_noisy = compute_noise_floor([r1, r2, r3], expected_delta=5.0)
    assert too_noisy["replicate_count"] == 3
    assert too_noisy["shared_task_count"] == 3
    assert too_noisy["decision_flip_task_count"] == 2
    assert too_noisy["decision_flip_rate"] == 66.67
    assert too_noisy["mde_95_single_run"] > 5.0
    assert too_noisy["gate_pass"] is False
    assert too_noisy["verdict"] == "NOISE_TOO_HIGH"
    assert too_noisy["recommended_repeats"] > 1
    assert too_noisy["flaky_tasks"][0]["task_id"] in {"t1", "t2"}

    ok_gate = compute_noise_floor([r1, r2, r3], expected_delta=150.0)
    assert ok_gate["gate_pass"] is True
    assert ok_gate["verdict"] == "OK"
    assert "Top Flaky Tasks" in render_noise_floor_markdown(ok_gate)


def test_hierarchical_bootstrap_two_level() -> None:
    b1 = _make_report([
        _task_row("t1", norm_score=0.0, dec_score=0.0, decision="merge_ready"),
        _task_row("t2", norm_score=0.0, dec_score=0.0, decision="merge_ready"),
        _task_row("t3", norm_score=50.0),
        _task_row("t4", norm_score=50.0),
    ], mode="codex")
    b2 = _make_report([
        _task_row("t1", norm_score=0.0, dec_score=0.0, decision="merge_ready"),
        _task_row("t2", norm_score=20.0),
        _task_row("t3", norm_score=50.0),
        _task_row("t4", norm_score=50.0),
    ], mode="codex")
    m1 = _make_report([
        _task_row("t1", norm_score=100.0),
        _task_row("t2", norm_score=100.0),
        _task_row("t3", norm_score=100.0),
        _task_row("t4", norm_score=100.0),
    ])
    m2 = _make_report([
        _task_row("t1", norm_score=100.0),
        _task_row("t2", norm_score=100.0),
        _task_row("t3", norm_score=100.0),
        _task_row("t4", norm_score=90.0),
    ])
    stats = compute_hierarchical_bootstrap_stats([b1, b2], [m1, m2], n_resamples=500)
    assert stats["sampling_level"] == "two_level_tasks_x_runs"
    assert stats["baseline_replicates"] == 2
    assert stats["multi_agent_replicates"] == 2
    assert stats["mean_delta"] > 60.0
    assert stats["ci_95_low"] > 0.0
    assert stats["exceeds_noise_floor"] is True


# --------------------------------------------------------------------------- 2. Diagnostics & effort ladder
def test_a_held_repeat_is_removed_from_every_paired_metric() -> None:
    baseline = _make_report([_task_row("accepted"), _task_row("pending")])
    repeat = _make_report([_task_row("accepted"), _task_row("pending", norm_score=0)])
    repeat["tasks"][1]["grade"].update(needs_adjudication=True, score_eligible=False)
    comparison = compare_review_reports(
        baseline, baseline, baseline_replicates=[baseline, repeat],
        multi_agent_replicates=[baseline, baseline],
    )
    assert comparison["held_task_ids"] == comparison["excluded_task_ids"] == ["pending"]
    assert comparison["shared_task_count"] == comparison["statistical_significance"]["n"] == 1
    assert comparison["noise_floor"]["multi_agent"]["shared_task_count"] == 1
    assert comparison["head_to_head"]["ties"] == 1


def test_no_eligible_pairs_is_not_a_zero_score_or_a_tie() -> None:
    baseline = _make_report([_task_row("pending")])
    arbitration = {"tasks": [{"task_id": "pending", "classification": "PENDING_REVIEW", "score_eligible": False}]}
    report = compare_review_reports(baseline, baseline, arbitration_report=arbitration)
    assert report["shared_task_count"] == report["head_to_head"]["ties"] == 0
    assert report["subsets"]["all"]["baseline"]["percentage_score"] is None
    assert report["subsets"]["all"]["delta"]["mean_task_percentage"] is None
    assert report["statistical_significance"] == {"n": 0, "status": "NO_ELIGIBLE_PAIRS"}
    assert "No eligible pairs" in render_comparison_markdown(report)


def test_diagnose_floors_ties_all_fail_and_effort_ladder() -> None:
    base = _make_report([
        _task_row("t1", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0, loc_score=0.0),
        _task_row("t2", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0, loc_score=0.0),
        _task_row("t3", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0, loc_score=0.0),
        _task_row("t4", gt_label="merge_ready", decision="merge_ready", norm_score=100.0),
        _task_row("t5", gt_label="merge_ready", decision="merge_ready", norm_score=100.0),
    ], mode="codex")
    multi = _make_report([
        _task_row("t1", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0, loc_score=0.0),
        _task_row("t2", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0, loc_score=0.0),
        _task_row("t3", gt_label="request_changes", decision="merge_ready", dec_score=0.0, norm_score=0.0, loc_score=0.0),
        _task_row("t4", gt_label="merge_ready", decision="merge_ready", norm_score=100.0),
        _task_row("t5", gt_label="merge_ready", decision="merge_ready", norm_score=100.0),
    ])
    diag = diagnose_review_reports([base, multi])
    codes = {f["code"] for f in diag["findings"]}
    assert "POC_VERIFIED_FLOOR" in codes
    assert "LOCALIZATION_FLOOR" in codes
    assert "BLOCKING_RECALL_FLOOR" in codes
    assert "HIGH_TIE_RATE" in codes
    assert "ALL_FAIL_CLUSTER" in codes
    assert "FLAT_BLOCKING_RECALL" in codes
    assert diag["all_fail_count"] == 3
    assert "All-Fail Tasks" in render_diagnostics_markdown(diag)

    # Effort monotonicity: non-monotonic triggers warning
    e_low = _make_report([_task_row("t1", norm_score=80.0)], effort="low")
    e_med = _make_report([_task_row("t1", norm_score=70.0)], effort="medium")
    e_high = _make_report([_task_row("t1", norm_score=60.0)], effort="high")
    diag_eff = diagnose_review_reports([e_low, e_med, e_high])
    assert any(f["code"] == "NON_MONOTONIC_EFFORT" for f in diag_eff["findings"])

    # compare_review_reports attaches diagnostics + gain attribution
    comp = compare_review_reports(base, multi)
    assert "diagnostics" in comp
    md = render_comparison_markdown(comp)
    assert "Automated Diagnostics" in md


# --------------------------------------------------------------------------- 3. Pitfall memory temporal split & gate
def test_pitfall_hygiene_and_causal_as_of_ts(tmp_path: Path) -> None:
    assert check_pitfall_hygiene(
        "Check PR #14126 in src/_pytest/config/__init__.py via _private_fn https://github.com/a/b/pull/1",
        source_task_id="pytest-pr-14126-b08dfb62",
        source_pr=14126,
        source_paths=["src/_pytest/config/__init__.py"],
    )
    assert check_pitfall_hygiene(
        "Use __init__ carefully when validating bounds on public parameters."
    ) == []

    mem = PitfallMemoryStore(tmp_path / "mem")
    # Dirty candidate rejected when enforce_hygiene=True
    rejected = mem.stage_lesson(
        repo="o/r",
        source_task_id="o-r-1",
        source_pr=1,
        paths=["src/pkg/mod.py"],
        findings=["See src/pkg/mod.py and PR #1"],
        improvements=[],
        source_snapshot_ts="2026-01-10T00:00:00Z",
    )
    assert rejected is None

    # Clean past & future active facts
    f_past = mem.record_lesson(
        repo="o/r",
        source_task_id="o-r-1",
        source_pr=1,
        paths=[],
        findings=["Always verify return value contract on empty input."],
        improvements=[],
        source_snapshot_ts="2026-01-01T00:00:00Z",
    )
    f_future = mem.record_lesson(
        repo="o/r",
        source_task_id="o-r-2",
        source_pr=2,
        paths=[],
        findings=["Always verify exception type on overflow input."],
        improvements=[],
        source_snapshot_ts="2026-06-01T00:00:00Z",
    )
    assert f_past is not None and f_future is not None

    _, hits = mem.retrieve_for_task(
        repo="o/r",
        task_id="o-r-99",
        pr_number=99,
        query_text="return value empty input exception overflow",
        paths=[],
        min_score=0.1,
        as_of_ts="2026-03-01T00:00:00Z",
    )
    hit_ids = {h["id"] for h in hits}
    assert f_past["id"] in hit_ids
    assert f_future["id"] not in hit_ids


def test_temporal_split_keeps_pairs_together_and_memory_gate(tmp_path: Path) -> None:
    pkgs = tmp_path / "packages"
    pkgs.mkdir()
    specs = [
        ("r-pr-1-before", "o/r", 1, "2026-01-01T00:00:00Z"),
        ("r-pr-1-after", "o/r", 1, "2026-01-02T00:00:00Z"),
        ("r-pr-2-before", "o/r", 2, "2026-02-01T00:00:00Z"),
        ("r-pr-3-before", "o/r", 3, "2026-03-01T00:00:00Z"),
    ]
    manifest_tasks = []
    for tid, repo, pr, ts in specs:
        pdir = pkgs / tid
        pdir.mkdir()
        atomic_write_json(
            pdir / "ground_truth.json",
            {"task_id": tid, "repo": repo, "pr_number": pr, "snapshot_ts": ts},
        )
        manifest_tasks.append({"task_id": tid, "repo": repo, "package_dir": str(pdir), "status": "ok"})
    atomic_write_json(pkgs / "manifest.json", {"tasks": manifest_tasks})

    split = split_packages_temporally(pkgs, train_ratio=0.67)
    assert split["leaked_prs"] == []
    assert "r-pr-1-before" in split["train_task_ids"]
    assert "r-pr-1-after" in split["train_task_ids"]
    assert "r-pr-3-before" in split["test_task_ids"]

    # Promotion gate: Train up + Test flat -> ROLLBACK (suspected overfitting)
    mem = PitfallMemoryStore(tmp_path / "mem")
    cand = mem.stage_lesson(
        repo="o/r",
        source_task_id="r-pr-1-before",
        source_pr=1,
        paths=[],
        findings=["Check boundary conditions on empty inputs."],
        improvements=[],
        source_snapshot_ts="2026-01-01T00:00:00Z",
    )
    assert cand is not None and cand["status"] == "candidate"

    b_tr = _make_report([_task_row("r-pr-1-before", norm_score=50.0)])
    c_tr = _make_report([_task_row("r-pr-1-before", norm_score=90.0)])
    b_te = _make_report([_task_row("r-pr-3-before", norm_score=50.0)])
    c_te_flat = _make_report([_task_row("r-pr-3-before", norm_score=50.0)])

    res_overfit = evaluate_memory_promotion(
        memory=mem,
        candidate_fact_ids=[cand["id"]],
        baseline_train_report=b_tr,
        candidate_train_report=c_tr,
        baseline_test_report=b_te,
        candidate_test_report=c_te_flat,
        ledger_path=tmp_path / "mem_ledger.jsonl",
    )
    assert res_overfit["decision"] == "ROLLBACK"
    assert res_overfit["reason"] == "suspected_overfitting_train_up_test_flat"
    assert mem.load_snapshot()["facts"][cand["id"]]["status"] == "rolled_back"

    # Re-stage & Test up -> PROMOTE
    c_te_up = _make_report([_task_row("r-pr-3-before", norm_score=80.0)])
    res_promote = evaluate_memory_promotion(
        memory=mem,
        candidate_fact_ids=[cand["id"]],
        baseline_train_report=b_tr,
        candidate_train_report=c_tr,
        baseline_test_report=b_te,
        candidate_test_report=c_te_up,
        ledger_path=tmp_path / "mem_ledger.jsonl",
    )
    assert res_promote["decision"] == "PROMOTE"
    assert res_promote["reason"] == "dual_improvement"
    assert mem.load_snapshot()["facts"][cand["id"]]["status"] == "active"
    assert len(load_ledger(tmp_path / "mem_ledger.jsonl")) == 2


# --------------------------------------------------------------------------- 4. Cost hillclimbing & Pareto
def test_usd_pricing_neighbors_pareto_and_hillclimb(tmp_path: Path) -> None:
    pricing = load_pricing_table(input_per_m=2.0, output_per_m=10.0, cached_input_per_m=0.5)
    cost = estimate_usage_cost_usd(
        {"prompt_tokens": 1_000_000, "cached_tokens": 500_000, "completion_tokens": 100_000},
        pricing["*"],
    )
    assert cost == pytest.approx(0.5 * 2.0 + 0.5 * 0.5 + 0.1 * 10.0)

    cfg = ReviewAgentConfig(model="gpt-4.1", effort="high", review_depth="deep", voter_count=2)
    neighbors = generate_cheaper_neighbors(cfg, model_ladder=("gpt-4.1", "gpt-4.1-mini"))
    axes = [n["changed_axis"] for n in neighbors]
    assert axes == ["token_efficient", "review_depth", "effort", "voter_count", "model"]

    pareto = compute_pareto_frontier([
        {"label": "expensive_good", "mean_task_percentage": 80.0, "cost_value": 10.0},
        {"label": "dominated", "mean_task_percentage": 75.0, "cost_value": 12.0},
        {"label": "cheap_good", "mean_task_percentage": 80.0, "cost_value": 4.0},
        {"label": "ultra_cheap", "mean_task_percentage": 60.0, "cost_value": 1.0},
    ])
    opt_labels = {c["label"] for c in pareto["frontier"]}
    assert opt_labels == {"ultra_cheap", "cheap_good"}

    # Live hillclimb with deterministic mocked evaluator
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    tasks_manifest = []
    for idx, (tid, ts) in enumerate((("tr1", "2026-01-01T00:00:00Z"), ("tr2", "2026-01-02T00:00:00Z"), ("te1", "2026-02-01T00:00:00Z"))):
        pdir = pkgs / tid
        pdir.mkdir()
        atomic_write_json(pdir / "ground_truth.json", {"task_id": tid, "repo": "o/r", "pr_number": idx + 1, "snapshot_ts": ts})
        tasks_manifest.append({"task_id": tid, "repo": "o/r", "package_dir": str(pdir), "status": "ok"})
    atomic_write_json(pkgs / "manifest.json", {"tasks": tasks_manifest})

    def fake_eval(c: ReviewAgentConfig, task_ids: list[str], out_path: Path) -> dict:
        # token_efficient cuts tokens in half and keeps score; review_depth="standard" drops holdout score
        if c.review_depth == "standard":
            rows = [_task_row(tid, norm_score=40.0, prompt_tokens=300) for tid in task_ids]
        elif c.token_efficient:
            rows = [_task_row(tid, norm_score=80.0, prompt_tokens=500) for tid in task_ids]
        else:
            rows = [_task_row(tid, norm_score=80.0, prompt_tokens=1000) for tid in task_ids]
        return _make_report(rows, model=c.model, effort=c.effort, depth=c.review_depth)

    hc = run_cost_hillclimb(
        pkgs,
        start_config=cfg,
        max_steps=3,
        stagnation_limit=2,
        pricing_table=pricing,
        evaluator=fake_eval,
        out_dir=tmp_path / "hc_out",
    )
    assert hc["best_config"]["token_efficient"] is True
    assert hc["steps"][0]["decision"] == "KEEP"
    assert any(s["decision"] == "ROLLBACK" and s["reason"] == "holdout_score_regression" for s in hc["steps"])
    assert (tmp_path / "hc_out" / "COST_HILLCLIMB_REPORT.md").is_file()
    assert len(load_ledger(tmp_path / "hc_out" / "hillclimb_ledger.jsonl")) == len(hc["steps"])


# --------------------------------------------------------------------------- 5. CLI integration
def test_new_cli_commands_parse_and_run_offline(tmp_path: Path) -> None:
    parser = _build_parser()
    ns_n = parser.parse_args(["review-noise-floor", "--report", "a.json", "--report", "b.json", "--expected-delta", "5.0"])
    assert ns_n.expected_delta == 5.0

    ns_d = parser.parse_args(["review-diagnose", "--report", "a.json", "--saturation", "90"])
    assert ns_d.saturation == 90.0

    ns_m = parser.parse_args(["review-memory-gate", "--split-only", "--packages", str(tmp_path)])
    assert ns_m.split_only is True

    ns_c = parser.parse_args(["review-hillclimb-cost", "--report", "a=a.json", "--cost-input-per-m", "2.0"])
    assert ns_c.cost_input_per_m == 2.0

    # End-to-end offline CLI execution for review-diagnose and review-hillclimb-cost
    rep_a = tmp_path / "a.json"
    rep_b = tmp_path / "b.json"
    atomic_write_json(rep_a, _make_report([_task_row("t1", norm_score=60.0)], mode="codex"))
    atomic_write_json(rep_b, _make_report([_task_row("t1", norm_score=80.0, prompt_tokens=500)]))

    diag_md = tmp_path / "diag.md"
    assert main(["review-diagnose", "--report", str(rep_a), "--report", str(rep_b), "--out", str(diag_md)]) == 0
    assert diag_md.is_file()

    pareto_md = tmp_path / "pareto.md"
    assert main([
        "review-hillclimb-cost",
        "--report", f"a={rep_a}",
        "--report", f"b={rep_b}",
        "--cost-input-per-m", "2.0",
        "--cost-output-per-m", "8.0",
        "--out", str(pareto_md),
    ]) == 0
    assert pareto_md.is_file()

    # Offline analyze_cost_pareto smoke
    p_res = analyze_cost_pareto(
        [("a", json.loads(rep_a.read_text())), ("b", json.loads(rep_b.read_text()))],
        pricing_table=load_pricing_table(input_per_m=2.0, output_per_m=8.0),
    )
    assert p_res["frontier"][0]["label"] == "b"
