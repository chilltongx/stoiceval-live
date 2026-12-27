"""Single-Agent vs Multi-Agent PR review benchmarking, comparison, and Markdown reporting."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from stoiceval_live.adapters.llm import StructuredLLMProvider
from stoiceval_live.config import RepoProfile
from stoiceval_live.engine.cost_hillclimb import (
    estimate_usage_cost_usd,
    resolve_model_pricing,
)
from stoiceval_live.engine.review_diagnostics import (
    compute_noise_floor,
    diagnose_review_reports,
)
from stoiceval_live.engine.review_pipeline import run_multi_agent_review_eval
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.runtime.review_grader import (
    ReviewGrade,
    summarize_fix_pairs,
    summarize_review_grades,
)
from stoiceval_live.supervision.protocol import export_mermaid_sequence, load_messages
from stoiceval_live.utils import atomic_write_json, atomic_write_text

_GRADE_FIELDS = frozenset(ReviewGrade.__dataclass_fields__.keys())


def _extract_usage_tokens(usage: Any) -> int:
    if not isinstance(usage, dict):
        return 0
    total = usage.get("total_tokens")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return int(total)
    p = usage.get("prompt_tokens")
    c = usage.get("completion_tokens")
    p_val = int(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else 0
    c_val = int(c) if isinstance(c, (int, float)) and not isinstance(c, bool) else 0
    return p_val + c_val


def compute_subset_metrics(
    tasks: list[dict[str, Any]],
    *,
    model: str | None = None,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute objective grading, PoC, localization, noise-filtering, and cost metrics."""
    ok_items = [
        item
        for item in tasks
        if item.get("status") == "ok" and isinstance(item.get("grade"), dict)
    ]
    grades = [
        ReviewGrade(**{k: v for k, v in item["grade"].items() if k in _GRADE_FIELDS})
        for item in ok_items
    ]
    poc_details = [item.get("poc_detail") for item in ok_items]
    summary = summarize_review_grades(grades, poc_details=poc_details)

    exact_decision_count = sum(
        grade.predicted_decision == grade.ground_truth_label
        or (grade.ground_truth_label == "reverted" and grade.predicted_decision != "merge_ready")
        for grade in grades if grade.score_eligible
    )
    blocking_grades = [g for g in grades if g.score_eligible and g.ground_truth_label != "merge_ready"]
    avg_localization_score = (
        round(sum(g.localization_score for g in blocking_grades) / len(blocking_grades), 4)
        if blocking_grades
        else 0.0
    )
    poc_verified_count = sum(
        1
        for item, grade in zip(ok_items, grades)
        if grade.score_eligible and (bool(item.get("poc_verified")) or bool(grade.poc_verified))
    )
    total_tokens = sum(_extract_usage_tokens(item.get("usage")) for item in ok_items)
    total_seconds = round(
        sum(
            float(item["seconds"])
            for item in ok_items
            if isinstance(item.get("seconds"), (int, float))
            and not isinstance(item.get("seconds"), bool)
        ),
        2,
    )
    filtered_noise_total = sum(
        int((item.get("multi_agent") or {}).get("filtered_noise_count") or 0)
        for item in ok_items
        if isinstance(item.get("multi_agent"), dict)
    )

    pricing, _ = resolve_model_pricing(model or "", pricing_table) if (model or pricing_table) else (None, "unknown")
    total_cost_usd: float | None = None
    cost_per_task_cents: float | None = None
    if pricing is not None:
        acc = 0.0
        for item in ok_items:
            c = estimate_usage_cost_usd(item.get("usage"), pricing)
            if c is not None:
                acc += c
        total_cost_usd = round(acc, 6)
        if ok_items:
            cost_per_task_cents = round((acc / len(ok_items)) * 100.0, 4)

    return {
        **summary,
        "exact_decision_count": exact_decision_count,
        "avg_localization_score": avg_localization_score,
        "poc_verified_count": poc_verified_count,
        "total_tokens": total_tokens,
        "total_seconds": total_seconds,
        "filtered_noise_total": filtered_noise_total,
        "total_cost_usd": total_cost_usd,
        "cost_per_task_cents": cost_per_task_cents,
    }


def _compute_deltas(base: dict[str, Any], multi: dict[str, Any]) -> dict[str, Any]:
    numeric_keys = (
        "percentage_score",
        "mean_task_percentage",
        "total_score",
        "exact_decision_count",
        "blocking_caught",
        "blocking_recall",
        "merge_ready_false_blocks",
        "false_block_rate",
        "avg_localization_score",
        "poc_verified_count",
        "filtered_noise_total",
        "total_tokens",
        "total_seconds",
        "total_cost_usd",
        "cost_per_task_cents",
    )
    deltas: dict[str, Any] = {}
    for key in numeric_keys:
        b_val = base.get(key)
        m_val = multi.get(key)
        if isinstance(b_val, (int, float)) and isinstance(m_val, (int, float)):
            diff = m_val - b_val
            deltas[key] = round(diff, 4) if isinstance(diff, float) else diff
        else:
            deltas[key] = None
    return deltas


def _build_subset_comparison(
    base_tasks: list[dict[str, Any]],
    multi_tasks: list[dict[str, Any]],
    *,
    base_model: str | None = None,
    multi_model: str | None = None,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    base_metrics = compute_subset_metrics(base_tasks, model=base_model, pricing_table=pricing_table)
    multi_metrics = compute_subset_metrics(multi_tasks, model=multi_model, pricing_table=pricing_table)
    if not base_tasks and not multi_tasks:
        for metrics in (base_metrics, multi_metrics):
            metrics.update(percentage_score=None, mean_task_percentage=None)
    return {
        "count": len(base_tasks),
        "baseline": base_metrics,
        "multi_agent": multi_metrics,
        "delta": _compute_deltas(base_metrics, multi_metrics),
    }


def compute_paired_bootstrap_stats(
    per_task: list[dict[str, Any]],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI and one-sided sign-flip permutation p-value."""
    deltas = [float(r["delta_normalized_score"]) for r in per_task]
    n = len(deltas)
    if n == 0:
        return {
            "n": 0,
            "mean_delta": 0.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
            "one_sided_p_value": 1.0,
        }
    obs_mean = sum(deltas) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(deltas[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))

    if obs_mean > 0:
        ge_count = 0
        for _ in range(n_resamples):
            perm_sum = sum(d if rng.random() < 0.5 else -d for d in deltas)
            if (perm_sum / n) >= obs_mean - 1e-12:
                ge_count += 1
        p_val = (ge_count + 1) / (n_resamples + 1)
    else:
        p_val = 1.0

    return {
        "n": n,
        "mean_delta": round(obs_mean, 2),
        "ci_95_low": round(boot_means[low_idx], 2),
        "ci_95_high": round(boot_means[high_idx], 2),
        "one_sided_p_value": round(p_val, 4),
    }


def compute_hierarchical_bootstrap_stats(
    baseline_reports: list[dict[str, Any]],
    multi_reports: list[dict[str, Any]],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
    expected_delta: float | None = None,
) -> dict[str, Any]:
    """Compute 2-level (tasks x replicate runs) paired bootstrap 95% CI and noise-floor check."""
    if not baseline_reports or not multi_reports:
        raise ValueError("Both baseline_reports and multi_reports must be non-empty")

    def _ok_map(rep: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for item in rep.get("tasks") or []:
            if (
                isinstance(item, dict)
                and item.get("task_id")
                and item.get("status") == "ok"
                and isinstance(item.get("grade"), dict)
                and item["grade"].get("score_eligible", True)
            ):
                out[str(item["task_id"])] = float(
                    item["grade"].get("normalized_score") or 0.0
                )
        return out

    b_maps = [_ok_map(r) for r in baseline_reports]
    m_maps = [_ok_map(r) for r in multi_reports]
    all_maps = [*b_maps, *m_maps]
    shared_ids = sorted(set.intersection(*(set(m.keys()) for m in all_maps))) if all_maps else []
    n = len(shared_ids)
    kb = len(b_maps)
    km = len(m_maps)

    if n == 0:
        return {
            "n": 0,
            "baseline_replicates": kb,
            "multi_agent_replicates": km,
            "sampling_level": "two_level_tasks_x_runs" if (kb > 1 or km > 1) else "tasks_only",
            "mean_delta": 0.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
            "one_sided_p_value": 1.0,
            "combined_mde_95": 0.0,
            "exceeds_noise_floor": False,
        }

    b_scores = [[m[tid] for m in b_maps] for tid in shared_ids]
    m_scores = [[m[tid] for m in m_maps] for tid in shared_ids]
    task_deltas = [
        (sum(ms) / km) - (sum(bs) / kb) for bs, ms in zip(b_scores, m_scores)
    ]
    obs_mean = sum(task_deltas) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _t in range(n):
            idx = rng.randrange(n)
            bs = b_scores[idx]
            ms = m_scores[idx]
            b_mean = (
                bs[0]
                if kb == 1
                else sum(bs[rng.randrange(kb)] for _ in range(kb)) / kb
            )
            m_mean = (
                ms[0]
                if km == 1
                else sum(ms[rng.randrange(km)] for _ in range(km)) / km
            )
            total += m_mean - b_mean
        boot_means.append(total / n)
    boot_means.sort()
    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))

    if obs_mean > 0:
        ge_count = 0
        for _ in range(n_resamples):
            perm_sum = sum(d if rng.random() < 0.5 else -d for d in task_deltas)
            if (perm_sum / n) >= obs_mean - 1e-12:
                ge_count += 1
        p_val = (ge_count + 1) / (n_resamples + 1)
    else:
        p_val = 1.0

    b_noise = compute_noise_floor(baseline_reports, expected_delta=expected_delta) if kb >= 2 else None
    m_noise = compute_noise_floor(multi_reports, expected_delta=expected_delta) if km >= 2 else None
    var_sum = 0.0
    if b_noise is not None:
        var_sum += (float(b_noise["noise_sigma"]) ** 2) / kb
    if m_noise is not None:
        var_sum += (float(m_noise["noise_sigma"]) ** 2) / km
    combined_mde_95 = round(1.96 * math.sqrt(var_sum), 2) if var_sum > 0 else 0.0
    exceeds_noise_floor = bool(abs(obs_mean) > combined_mde_95) if var_sum > 0 else None

    return {
        "n": n,
        "baseline_replicates": kb,
        "multi_agent_replicates": km,
        "sampling_level": "two_level_tasks_x_runs" if (kb > 1 or km > 1) else "tasks_only",
        "mean_delta": round(obs_mean, 2),
        "ci_95_low": round(boot_means[low_idx], 2),
        "ci_95_high": round(boot_means[high_idx], 2),
        "one_sided_p_value": round(p_val, 4),
        "combined_mde_95": combined_mde_95,
        "exceeds_noise_floor": exceeds_noise_floor,
    }


def compare_review_reports(
    baseline_report: dict[str, Any],
    multi_agent_report: dict[str, Any],
    *,
    arbitration_report: dict[str, Any] | None = None,
    pairs: list[dict[str, str]] | None = None,
    baseline_label: str | None = None,
    multi_agent_label: str | None = None,
    baseline_replicates: list[dict[str, Any]] | None = None,
    multi_agent_replicates: list[dict[str, Any]] | None = None,
    expected_delta: float | None = None,
    pricing_table: dict[str, dict[str, float]] | None = None,
    include_diagnostics: bool = True,
) -> dict[str, Any]:
    """Compare Single-Agent baseline vs Multi-Agent report on Full and optional Clean subsets."""
    base_by_id = {
        str(t["task_id"]): t
        for t in (baseline_report.get("tasks") or [])
        if t.get("task_id")
    }
    multi_by_id = {
        str(t["task_id"]): t
        for t in (multi_agent_report.get("tasks") or [])
        if t.get("task_id")
    }
    reports = [baseline_report, multi_agent_report, *(baseline_replicates or []), *(multi_agent_replicates or [])]
    for key in ("release_id", "scoring_version", "memory_digest"):
        if len({report.get(key) for report in reports}) > 1:
            raise ValueError(f"Incomparable review reports: {key} differs")
    eligible_sets = [
        {
            str(row["task_id"]) for row in report.get("tasks", [])
            if row.get("task_id") and row.get("status") == "ok" and row.get("grade")
            and row["grade"].get("score_eligible", True)
            and not row["grade"].get("needs_adjudication")
        }
        for report in reports
    ]
    held = {
        str(row["task_id"]) for report in reports for row in report.get("tasks", [])
        if row.get("task_id") and row.get("grade") and (
            not row["grade"].get("score_eligible", True) or row["grade"].get("needs_adjudication")
        )
    }
    held.update(
        str(row["task_id"]) for row in (arbitration_report or {}).get("tasks", [])
        if row.get("task_id") and row.get("classification") == "PENDING_REVIEW"
    )
    matched = set.intersection(*eligible_sets) - held
    shared_ids = sorted(matched)

    def paired(report: dict[str, Any]) -> dict[str, Any]:
        return {
            **report, "tasks": [
                item for item in report.get("tasks", []) if str(item.get("task_id")) in matched
            ],
        }
    base_shared = [base_by_id[tid] for tid in shared_ids]
    multi_shared = [multi_by_id[tid] for tid in shared_ids]

    b_model = str(baseline_report.get("model") or "")
    m_model = str(multi_agent_report.get("model") or "")
    subsets: dict[str, Any] = {
        "all": _build_subset_comparison(
            base_shared,
            multi_shared,
            base_model=b_model,
            multi_model=m_model,
            pricing_table=pricing_table,
        ),
    }

    clean_ids: set[str] | None = None
    if arbitration_report is not None:
        clean_ids = {
            str(t["task_id"])
            for t in (arbitration_report.get("tasks") or [])
            if t.get("task_id") and t.get("score_eligible")
        }
        clean_shared = [tid for tid in shared_ids if tid in clean_ids]
        subsets["clean"] = _build_subset_comparison(
            [base_by_id[tid] for tid in clean_shared],
            [multi_by_id[tid] for tid in clean_shared],
            base_model=b_model,
            multi_model=m_model,
            pricing_table=pricing_table,
        )

    per_task: list[dict[str, Any]] = []
    wins = 0
    losses = 0
    ties = 0
    for tid in shared_ids:
        b_item = base_by_id[tid]
        m_item = multi_by_id[tid]
        b_grade = b_item.get("grade") or {}
        m_grade = m_item.get("grade") or {}
        b_norm = float(b_grade.get("normalized_score") or 0.0)
        m_norm = float(m_grade.get("normalized_score") or 0.0)
        delta_norm = round(m_norm - b_norm, 2)
        if delta_norm > 0.01:
            winner = "multi_agent"
            wins += 1
        elif delta_norm < -0.01:
            winner = "baseline"
            losses += 1
        else:
            winner = "tie"
            ties += 1
        per_task.append(
            {
                "task_id": tid,
                "ground_truth_label": m_grade.get("ground_truth_label")
                or b_grade.get("ground_truth_label")
                or "unknown",
                "is_clean": (tid in clean_ids) if clean_ids is not None else None,
                "baseline_decision": b_grade.get("predicted_decision"),
                "baseline_normalized_score": b_norm,
                "baseline_poc_verified": bool(b_item.get("poc_verified")),
                "multi_agent_decision": m_grade.get("predicted_decision"),
                "multi_agent_normalized_score": m_norm,
                "multi_agent_poc_verified": bool(m_item.get("poc_verified")),
                "filtered_noise_count": int(
                    (m_item.get("multi_agent") or {}).get("filtered_noise_count") or 0
                ),
                "delta_normalized_score": delta_norm,
                "winner": winner,
            }
        )

    per_task.sort(key=lambda row: (-row["delta_normalized_score"], row["task_id"]))

    b_label = baseline_label or str(baseline_report.get("model") or "single_agent")
    m_label = multi_agent_label or (
        f"{multi_agent_report.get('model') or 'multi_agent'} (multi-agent)"
    )

    b_reps = [paired(rep) for rep in (baseline_replicates or [baseline_report])]
    m_reps = [paired(rep) for rep in (multi_agent_replicates or [multi_agent_report])]
    if not matched:
        sig_stats = {"n": 0, "status": "NO_ELIGIBLE_PAIRS"}
    elif len(b_reps) > 1 or len(m_reps) > 1:
        sig_stats = compute_hierarchical_bootstrap_stats(
            b_reps, m_reps, expected_delta=expected_delta
        )
    else:
        sig_stats = compute_paired_bootstrap_stats(per_task)

    ma_win_rows = [r for r in per_task if r["winner"] == "multi_agent"]
    fp_reduction_wins = sum(1 for r in ma_win_rows if r["ground_truth_label"] == "merge_ready")
    recall_gain_wins = len(ma_win_rows) - fp_reduction_wins

    out: dict[str, Any] = {
        "baseline_label": b_label,
        "multi_agent_label": m_label,
        "shared_task_count": len(shared_ids),
        "held_task_ids": sorted(held),
        "release_id": baseline_report.get("release_id"),
        "excluded_task_ids": sorted((base_by_id.keys() | multi_by_id.keys()) - set(shared_ids)),
        "head_to_head": {
            "multi_agent_wins": wins,
            "ties": ties,
            "baseline_wins": losses,
            "fp_reduction_wins": fp_reduction_wins,
            "recall_gain_wins": recall_gain_wins,
        },
        "statistical_significance": sig_stats,
        "subsets": subsets,
        "per_task": per_task,
    }
    if matched and (len(b_reps) >= 2 or len(m_reps) >= 2):
        out["noise_floor"] = {
            "baseline": compute_noise_floor(b_reps, expected_delta=expected_delta)
            if len(b_reps) >= 2
            else None,
            "multi_agent": compute_noise_floor(m_reps, expected_delta=expected_delta)
            if len(m_reps) >= 2
            else None,
        }
    if include_diagnostics and matched:
        out["diagnostics"] = diagnose_review_reports(
            [
                {**report, "tasks": [
                    row for row in report.get("tasks", []) if str(row.get("task_id")) not in held
                ]}
                for report in (baseline_report, multi_agent_report)
            ],
            labels=[b_label, m_label],
        )
    if pairs:
        b_pairs = summarize_fix_pairs(pairs, {tid: base_by_id[tid] for tid in shared_ids})
        m_pairs = summarize_fix_pairs(pairs, {tid: multi_by_id[tid] for tid in shared_ids})
        b_rate = b_pairs.get("pair_discrimination_rate")
        m_rate = m_pairs.get("pair_discrimination_rate")
        delta_rate = (
            round(m_rate - b_rate, 2)
            if isinstance(b_rate, (int, float)) and isinstance(m_rate, (int, float))
            else None
        )
        out["fix_pairs"] = {
            "baseline": b_pairs,
            "multi_agent": m_pairs,
            "delta_discrimination_rate": delta_rate,
        }
    return out


def _fmt_num(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def _fmt_delta(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.2f}{suffix}"
    sign = "+" if val > 0 else ""
    return f"{sign}{val}{suffix}"


def _render_subset_table(title: str, sub: dict[str, Any]) -> list[str]:
    b = sub["baseline"]
    m = sub["multi_agent"]
    d = sub["delta"]
    lines = [
        f"## {title} (n={sub['count']})",
        "",
        "| Metric | Single-Agent Baseline | Multi-Agent Crew | Delta |",
        "|---|---:|---:|---:|",
        f"| Percentage Score | {_fmt_num(b.get('percentage_score'), '%')} | {_fmt_num(m.get('percentage_score'), '%')} | {_fmt_delta(d.get('percentage_score'), '%')} |",
        f"| Mean Task Score | {_fmt_num(b.get('mean_task_percentage'), '%')} | {_fmt_num(m.get('mean_task_percentage'), '%')} | {_fmt_delta(d.get('mean_task_percentage'), '%')} |",
        f"| Exact Decisions | {b.get('exact_decision_count', 0)}/{b.get('count', 0)} | {m.get('exact_decision_count', 0)}/{m.get('count', 0)} | {_fmt_delta(d.get('exact_decision_count'))} |",
        f"| Blocking Recall | {_fmt_num(b.get('blocking_recall'), '%')} | {_fmt_num(m.get('blocking_recall'), '%')} | {_fmt_delta(d.get('blocking_recall'), '%')} |",
        f"| False Blocks (FP) | {b.get('merge_ready_false_blocks', 0)}/{b.get('merge_ready_total', 0)} ({_fmt_num(b.get('false_block_rate'), '%')}) | {m.get('merge_ready_false_blocks', 0)}/{m.get('merge_ready_total', 0)} ({_fmt_num(m.get('false_block_rate'), '%')}) | {_fmt_delta(d.get('merge_ready_false_blocks'))} |",
        f"| PoC Verified | {b.get('poc_verified_count', 0)} | {m.get('poc_verified_count', 0)} | {_fmt_delta(d.get('poc_verified_count'))} |",
        f"| Avg Localization Score | {_fmt_num(b.get('avg_localization_score'))} | {_fmt_num(m.get('avg_localization_score'))} | {_fmt_delta(d.get('avg_localization_score'))} |",
        f"| Filtered Noise Findings | {b.get('filtered_noise_total', 0)} | {m.get('filtered_noise_total', 0)} | {_fmt_delta(d.get('filtered_noise_total'))} |",
        f"| Total Tokens | {b.get('total_tokens', 0)} | {m.get('total_tokens', 0)} | {_fmt_delta(d.get('total_tokens'))} |",
        f"| Total Seconds | {_fmt_num(b.get('total_seconds'), 's')} | {_fmt_num(m.get('total_seconds'), 's')} | {_fmt_delta(d.get('total_seconds'), 's')} |",
    ]
    if b.get("total_cost_usd") is not None or m.get("total_cost_usd") is not None:
        lines.append(
            f"| Estimated Cost (USD) | ${_fmt_num(b.get('total_cost_usd'))} | ${_fmt_num(m.get('total_cost_usd'))} | {_fmt_delta(d.get('total_cost_usd'), '$')} |"
        )
        lines.append(
            f"| Cost / Task (¢) | {_fmt_num(b.get('cost_per_task_cents'), '¢')} | {_fmt_num(m.get('cost_per_task_cents'), '¢')} | {_fmt_delta(d.get('cost_per_task_cents'), '¢')} |"
        )
    lines.append("")
    return lines


def render_comparison_markdown(
    comparison: dict[str, Any],
    *,
    mermaid_sequence: str | None = None,
) -> str:
    """Render a publication-ready Markdown report comparing Single-Agent vs Multi-Agent."""
    h2h = comparison["head_to_head"]
    sig = comparison.get("statistical_significance") or {}
    sig_line = (
        f"- **Statistical Significance**: Mean Δ **{_fmt_delta(sig.get('mean_delta'), '%')}** "
        f"(95% Bootstrap CI: [{_fmt_delta(sig.get('ci_95_low'), '%')}, {_fmt_delta(sig.get('ci_95_high'), '%')}], "
        f"one-sided p={sig.get('one_sided_p_value', 1.0):.4f})"
        if sig.get("n")
        else ""
    )
    parts = [
        "# Single-Agent vs Multi-Agent PR Review Comparison Report",
        "",
        f"- **Baseline**: `{comparison['baseline_label']}`",
        f"- **Multi-Agent**: `{comparison['multi_agent_label']}`",
        f"- **Shared Tasks**: **{comparison['shared_task_count']}**",
        f"- **Head-to-Head**: Multi-Agent Wins **{h2h['multi_agent_wins']}** | Ties **{h2h['ties']}** | Baseline Wins **{h2h['baseline_wins']}**",
    ]
    if sig_line:
        parts.append(sig_line)
    if comparison.get("held_task_ids"):
        parts.append(f"- Pending review excludes {len(comparison['held_task_ids'])} task(s) from both arms.")
    if not comparison["shared_task_count"]:
        parts.append("No eligible pairs remain. Scores and significance are unavailable.")
    if h2h.get("multi_agent_wins", 0) > 0:
        parts.append(
            f"- **Gain Attribution**: {h2h.get('fp_reduction_wins', 0)}/{h2h['multi_agent_wins']} "
            f"Multi-Agent wins from `merge_ready` false-block elimination, "
            f"{h2h.get('recall_gain_wins', 0)}/{h2h['multi_agent_wins']} from blocking-defect recall."
        )
    parts.append("")

    diag = comparison.get("diagnostics")
    if isinstance(diag, dict) and (diag.get("findings") or []):
        parts.extend(
            [
                f"## Automated Diagnostics (`{diag.get('health', 'WARN')}`)",
                "",
            ]
        )
        for f in diag["findings"]:
            parts.append(f"- **[{f['severity'].upper()}] `{f['code']}`** ({f['report']}): {f['message']}")
        if diag.get("all_fail_count", 0) > 0:
            parts.append(
                f"- **Action**: {diag['all_fail_count']} shared task(s) failed in both arms — "
                "route to `stoiceval-live review-arbitrate`."
            )
        parts.append("")

    subsets = comparison["subsets"]
    parts.extend(_render_subset_table("Full Benchmark", subsets["all"]))
    if "clean" in subsets and subsets["clean"]["count"] > 0:
        parts.extend(_render_subset_table("Arbitration-Clean Subset", subsets["clean"]))

    fix_pairs = comparison.get("fix_pairs")
    if isinstance(fix_pairs, dict):
        bp = fix_pairs.get("baseline") or {}
        mp = fix_pairs.get("multi_agent") or {}
        if int(bp.get("evaluated_pairs") or 0) > 0 or int(mp.get("evaluated_pairs") or 0) > 0:
            parts.extend(
                [
                    "## Before/After-Fix Pair Discrimination",
                    "",
                    "| Metric | Single-Agent Baseline | Multi-Agent Crew | Delta |",
                    "|---|---:|---:|---:|",
                    f"| Evaluated Pairs | {bp.get('evaluated_pairs', 0)} | {mp.get('evaluated_pairs', 0)} | 0 |",
                    f"| Ideal Discrimination (block before, pass after) | {bp.get('ideal_discrimination', 0)} | {mp.get('ideal_discrimination', 0)} | {_fmt_delta((mp.get('ideal_discrimination', 0)) - (bp.get('ideal_discrimination', 0)))} |",
                    f"| Pair Discrimination Rate | {_fmt_num(bp.get('pair_discrimination_rate'), '%')} | {_fmt_num(mp.get('pair_discrimination_rate'), '%')} | {_fmt_delta(fix_pairs.get('delta_discrimination_rate'), '%')} |",
                    f"| Persistent False Blocks | {bp.get('persistent_false_block', 0)} | {mp.get('persistent_false_block', 0)} | {_fmt_delta((mp.get('persistent_false_block', 0)) - (bp.get('persistent_false_block', 0)))} |",
                    f"| Missed Before | {bp.get('missed_before_clean_after', 0)} | {mp.get('missed_before_clean_after', 0)} | {_fmt_delta((mp.get('missed_before_clean_after', 0)) - (bp.get('missed_before_clean_after', 0)))} |",
                    "",
                ]
            )

    parts.extend(
        [
            "## Per-Task Breakdown (Sorted by Score Gain)",
            "",
            "| Task | GT Label | Baseline | Multi-Agent | Delta | Filtered Noise | Winner |",
            "|---|---|---|---|---:|---:|---|",
        ]
    )
    for row in comparison["per_task"]:
        b_cell = f"`{row['baseline_decision']}` ({row['baseline_normalized_score']:.1f}%)"
        m_cell = f"`{row['multi_agent_decision']}` ({row['multi_agent_normalized_score']:.1f}%)"
        delta_str = _fmt_delta(row["delta_normalized_score"], "%")
        parts.append(
            f"| `{row['task_id']}` | `{row['ground_truth_label']}` | {b_cell} | {m_cell} | {delta_str} | {row['filtered_noise_count']} | {row['winner']} |"
        )
    parts.append("")

    if mermaid_sequence:
        parts.extend(
            [
                "## Sample Multi-Agent Protocol Sequence",
                "",
                "```mermaid",
                mermaid_sequence.strip(),
                "```",
                "",
            ]
        )
    return "\n".join(parts)


def run_single_vs_multi_compare(
    packages_dir: Path,
    *,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "medium",
    multi_depth: str = "deep",
    scoring_version: str = "v5",
    voter_count: int = 2,
    max_panel_workers: int = 2,
    repo_profiles: dict[str, RepoProfile] | None = None,
    task_ids: list[str] | None = None,
    approved_from: Path | None = None,
    arbitration_path: Path | None = None,
    agent_memory: PitfallMemoryStore | None = None,
    repository_memory: Path | None = None,
    verify_poc: bool = True,
    workers: int = 1,
    resume: bool = True,
    token_efficient: bool = False,
    lang: str = "en",
    out_dir: Path,
) -> dict[str, Any]:
    """Run matched Single-Agent (quick 1-pass) vs Multi-Agent panel and emit COMPARISON_REPORT.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    single_trace_dir = out_dir / "traces_single"
    multi_trace_dir = out_dir / "traces_multi"

    baseline_report = run_multi_agent_review_eval(
        packages_dir,
        llm=llm,
        model=model,
        effort=effort,
        review_depth="quick",
        scoring_version=scoring_version,
        repo_profiles=repo_profiles,
        task_ids=task_ids,
        verify_poc=verify_poc,
        workers=workers,
        resume=resume,
        approved_from=approved_from,
        agent_memory=agent_memory,
        repository_memory=repository_memory,
        lang=lang,
        out_path=out_dir / "single_agent.json",
        trace_dir=single_trace_dir,
    )
    multi_report = run_multi_agent_review_eval(
        packages_dir,
        llm=llm,
        model=model,
        effort=effort,
        review_depth=multi_depth,
        scoring_version=scoring_version,
        repo_profiles=repo_profiles,
        voter_count=voter_count,
        max_panel_workers=max_panel_workers,
        task_ids=task_ids,
        verify_poc=verify_poc,
        workers=workers,
        resume=resume,
        approved_from=approved_from,
        agent_memory=agent_memory,
        repository_memory=repository_memory,
        lang=lang,
        out_path=out_dir / "multi_agent.json",
        trace_dir=multi_trace_dir,
        token_efficient=token_efficient,
    )

    arb_report = (
        json.loads(arbitration_path.read_text(encoding="utf-8"))
        if arbitration_path is not None and arbitration_path.is_file()
        else None
    )
    manifest_path = packages_dir / "manifest.json"
    pairs = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("pairs")
        if manifest_path.is_file()
        else None
    )
    comparison = compare_review_reports(
        baseline_report,
        multi_report,
        arbitration_report=arb_report,
        pairs=pairs,
        baseline_label=f"{model} (single-agent quick)",
        multi_agent_label=f"{model} (multi-agent {multi_depth})",
    )

    mermaid_seq: str | None = None
    for trace_file in sorted(multi_trace_dir.glob("*.messages.jsonl")):
        msgs = load_messages(trace_file)
        if msgs:
            mermaid_seq = export_mermaid_sequence(msgs)
            break

    atomic_write_json(out_dir / "comparison.json", comparison)
    atomic_write_text(
        out_dir / "COMPARISON_REPORT.md",
        render_comparison_markdown(comparison, mermaid_sequence=mermaid_seq),
    )
    return comparison
