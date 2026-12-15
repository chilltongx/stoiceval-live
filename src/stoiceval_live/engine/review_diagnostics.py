"""Noise floor measurement, automated baseline diagnostics, and effort-monotonicity checks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from stoiceval_live.adapters.llm import StructuredLLMProvider
from stoiceval_live.config import RepoProfile
from stoiceval_live.engine.review_pipeline import run_multi_agent_review_eval
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.runtime.review_grader import ReviewGrade, summarize_review_grades
from stoiceval_live.utils import atomic_write_json, atomic_write_text

_GRADE_FIELDS = frozenset(ReviewGrade.__dataclass_fields__.keys())
_EFFORT_ORDER = ("low", "medium", "high")


def _extract_ok_tasks(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map task_id -> task dict for ok tasks with a valid grade dict."""
    out: dict[str, dict[str, Any]] = {}
    for item in report.get("tasks") or []:
        if (
            isinstance(item, dict)
            and item.get("task_id")
            and item.get("status") == "ok"
            and isinstance(item.get("grade"), dict)
            and item["grade"].get("score_eligible", True)
            and not item["grade"].get("needs_adjudication")
        ):
            out[str(item["task_id"])] = item
    return out


def _fmt_pct(val: Any) -> str:
    return f"{float(val):.2f}%" if isinstance(val, (int, float)) else "N/A"


def _compute_run_metrics(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute core review metrics on a list of ok task dicts."""
    grades = [
        ReviewGrade(**{k: v for k, v in item["grade"].items() if k in _GRADE_FIELDS})
        for item in tasks
    ]
    poc_details = [item.get("poc_detail") for item in tasks]
    summary = summarize_review_grades(grades, poc_details=poc_details)
    blocking_grades = [g for g in grades if g.ground_truth_label != "merge_ready"]
    avg_loc = (
        round(sum(g.localization_score for g in blocking_grades) / len(blocking_grades), 4)
        if blocking_grades
        else 0.0
    )
    poc_verified_count = sum(
        1
        for item, grade in zip(tasks, grades)
        if bool(item.get("poc_verified")) or bool(grade.poc_verified)
    )
    exact_decision_count = sum(1 for g in grades if g.decision_score >= 1.0)
    return {
        **summary,
        "exact_decision_count": exact_decision_count,
        "avg_localization_score": avg_loc,
        "poc_verified_count": poc_verified_count,
    }


def _sample_var(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((x - mean) ** 2 for x in values) / (n - 1)


def _sample_stdev(values: list[float]) -> float:
    return math.sqrt(_sample_var(values))


def compute_noise_floor(
    reports: list[dict[str, Any]],
    *,
    expected_delta: float | None = None,
    z_score: float = 1.96,
) -> dict[str, Any]:
    """Measure run-to-run noise floor, decision flip rate, and minimum detectable effect (MDE)."""
    if len(reports) < 2:
        raise ValueError("compute_noise_floor requires at least 2 replicate reports")
    if any(len({rep.get(key) for rep in reports}) > 1 for key in ("release_id", "scoring_version")):
        raise ValueError("Different releases or scoring versions cannot estimate run-to-run noise")

    k = len(reports)
    maps = [_extract_ok_tasks(rep) for rep in reports]
    all_ids = sorted(set().union(*(m.keys() for m in maps)))
    shared_ids = sorted(set.intersection(*(set(m.keys()) for m in maps))) if maps else []
    incomplete_ids = [tid for tid in all_ids if tid not in set(shared_ids)]

    per_run_counts = []
    per_run_error_rates = []
    for rep in reports:
        raw_tasks = list(rep.get("tasks") or [])
        total = len(raw_tasks)
        ok_n = sum(1 for t in raw_tasks if isinstance(t, dict) and t.get("status") == "ok")
        err_n = total - ok_n
        per_run_counts.append({"total": total, "ok": ok_n, "error": err_n})
        per_run_error_rates.append(round(err_n / total, 4) if total > 0 else 0.0)

    run_summaries = [_compute_run_metrics([m[tid] for tid in shared_ids]) for m in maps]
    run_mean_scores = [float(s["mean_task_percentage"]) for s in run_summaries]

    per_task: list[dict[str, Any]] = []
    within_vars: list[float] = []
    flip_count = 0
    pairwise_rates: list[float] = []
    total_pairs = k * (k - 1) // 2

    for tid in shared_ids:
        scores = [float((m[tid].get("grade") or {}).get("normalized_score") or 0.0) for m in maps]
        decisions = [str((m[tid].get("grade") or {}).get("predicted_decision") or "") for m in maps]
        gt_label = str((maps[0][tid].get("grade") or {}).get("ground_truth_label") or "unknown")
        var = _sample_var(scores)
        sd = math.sqrt(var)
        within_vars.append(var)
        flipped = len(set(decisions)) > 1
        if flipped:
            flip_count += 1
        diff_pairs = 0
        for i in range(k):
            for j in range(i + 1, k):
                if decisions[i] != decisions[j]:
                    diff_pairs += 1
        pair_rate = diff_pairs / total_pairs if total_pairs > 0 else 0.0
        pairwise_rates.append(pair_rate)

        per_task.append(
            {
                "task_id": tid,
                "ground_truth_label": gt_label,
                "mean_score": round(sum(scores) / k, 2),
                "stdev": round(sd, 2),
                "score_range": round(max(scores) - min(scores), 2),
                "decisions": decisions,
                "decision_flipped": flipped,
                "pairwise_flip_rate": round(100.0 * pair_rate, 2),
            }
        )

    n = len(shared_ids)
    within_task_mean_se = math.sqrt(sum(within_vars) / (n ** 2)) if n > 0 else 0.0
    empirical_run_stdev = _sample_stdev(run_mean_scores)
    noise_sigma = max(within_task_mean_se, empirical_run_stdev)
    mde_95_single_run = round(z_score * math.sqrt(2.0) * noise_sigma, 2)
    mde_by_repeats = {
        str(r): round(mde_95_single_run / math.sqrt(r), 2) for r in (1, 3, 5)
    }

    decision_flip_rate = round(100.0 * flip_count / n, 2) if n > 0 else 0.0
    mean_pairwise_flip_rate = (
        round(100.0 * (sum(pairwise_rates) / n), 2) if n > 0 else 0.0
    )

    gate_pass: bool | None = None
    recommended_repeats: int | None = None
    verdict = "MEASURED"
    recommendation = (
        f"Single-run 95% MDE is ±{mde_95_single_run:.2f}%. "
        "Any observed delta smaller than this MDE cannot be distinguished from run-to-run noise."
    )
    if expected_delta is not None:
        gate_pass = bool(expected_delta > mde_95_single_run)
        if mde_95_single_run <= 0:
            recommended_repeats = 1
        else:
            recommended_repeats = max(
                1, math.ceil((mde_95_single_run / max(expected_delta, 1e-6)) ** 2)
            )
        if gate_pass:
            verdict = "OK"
            recommendation = (
                f"Noise gate PASSED: expected delta (+{expected_delta:.2f}%) exceeds "
                f"single-run 95% MDE (±{mde_95_single_run:.2f}%)."
            )
        else:
            verdict = "NOISE_TOO_HIGH"
            recommendation = (
                f"Noise gate FAILED: expected delta (+{expected_delta:.2f}%) <= "
                f"single-run 95% MDE (±{mde_95_single_run:.2f}%). "
                f"Increase repeats to >= {recommended_repeats} per arm or expand task count before comparing/hillclimbing."
            )

    flaky_tasks = sorted(
        [t for t in per_task if t["decision_flipped"] or t["stdev"] > 0.0],
        key=lambda r: (-r["stdev"], -r["pairwise_flip_rate"], r["task_id"]),
    )

    return {
        "replicate_count": k,
        "shared_task_count": n,
        "incomplete_task_ids": incomplete_ids,
        "per_run_counts": per_run_counts,
        "per_run_error_rates": per_run_error_rates,
        "run_mean_task_percentages": [round(x, 2) for x in run_mean_scores],
        "within_task_mean_se": round(within_task_mean_se, 4),
        "empirical_run_stdev": round(empirical_run_stdev, 4),
        "noise_sigma": round(noise_sigma, 4),
        "mde_95_single_run": mde_95_single_run,
        "mde_by_repeats": mde_by_repeats,
        "decision_flip_task_count": flip_count,
        "decision_flip_rate": decision_flip_rate,
        "mean_pairwise_flip_rate": mean_pairwise_flip_rate,
        "expected_delta": expected_delta,
        "gate_pass": gate_pass,
        "recommended_repeats": recommended_repeats,
        "verdict": verdict,
        "recommendation": recommendation,
        "flaky_tasks": flaky_tasks,
        "per_task": per_task,
    }


def render_noise_floor_markdown(noise_report: dict[str, Any]) -> str:
    """Render a concise Markdown report for noise-floor measurements."""
    mde = noise_report.get("mde_by_repeats") or {}
    lines = [
        "# Noise Floor Report",
        "",
        f"- **Verdict**: `{noise_report['verdict']}`",
        f"- **Replicates**: {noise_report['replicate_count']} | **Shared Tasks**: {noise_report['shared_task_count']}",
        f"- **Run Mean Scores**: {noise_report['run_mean_task_percentages']}",
        f"- **Noise σ (single-run SD)**: {noise_report['noise_sigma']:.4f}% "
        f"(within-task SE={noise_report['within_task_mean_se']:.4f}%, empirical run SD={noise_report['empirical_run_stdev']:.4f}%)",
        f"- **95% MDE (1 run vs 1 run)**: ±{noise_report['mde_95_single_run']:.2f}%",
        f"- **95% MDE by Repeats**: 1x=±{mde.get('1', 0.0):.2f}% | 3x=±{mde.get('3', 0.0):.2f}% | 5x=±{mde.get('5', 0.0):.2f}%",
        f"- **Decision Flip Rate**: {noise_report['decision_flip_task_count']}/{noise_report['shared_task_count']} "
        f"({noise_report['decision_flip_rate']:.2f}%, mean pairwise flip {noise_report['mean_pairwise_flip_rate']:.2f}%)",
        f"- **Recommendation**: {noise_report['recommendation']}",
        "",
    ]
    flaky = noise_report.get("flaky_tasks") or []
    if flaky:
        lines.extend(
            [
                "## Top Flaky Tasks",
                "",
                "| Task | GT Label | Mean Score | Stdev | Range | Pairwise Flip % | Decisions |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in flaky[:20]:
            decs = ", ".join(row["decisions"])
            lines.append(
                f"| `{row['task_id']}` | `{row['ground_truth_label']}` | "
                f"{row['mean_score']:.1f}% | {row['stdev']:.2f} | {row['score_range']:.1f} | "
                f"{row['pairwise_flip_rate']:.1f}% | `{decs}` |"
            )
        lines.append("")
    return "\n".join(lines)


def run_noise_floor_eval(
    packages_dir: Path,
    *,
    llm: StructuredLLMProvider,
    model: str,
    repeats: int = 3,
    effort: str = "medium",
    review_depth: str = "auto",
    voter_count: int = 2,
    max_panel_workers: int = 3,
    repo_profiles: dict[str, RepoProfile] | None = None,
    task_ids: list[str] | None = None,
    approved_from: Path | None = None,
    agent_memory: PitfallMemoryStore | None = None,
    verify_poc: bool = True,
    workers: int = 1,
    resume: bool = False,
    token_efficient: bool = False,
    scoring_version: str = "v3",
    lang: str = "en",
    expected_delta: float | None = None,
    out_dir: Path,
) -> dict[str, Any]:
    """Execute N replicate runs of the same review configuration and measure the noise floor."""
    if repeats < 2:
        raise ValueError("repeats must be >= 2 for noise floor measurement")
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for idx in range(1, repeats + 1):
        rep = run_multi_agent_review_eval(
            packages_dir,
            llm=llm,
            model=model,
            effort=effort,
            review_depth=review_depth,
            repo_profiles=repo_profiles,
            voter_count=voter_count,
            max_panel_workers=max_panel_workers,
            task_ids=task_ids,
            verify_poc=verify_poc,
            workers=workers,
            resume=resume,
            approved_from=approved_from,
            agent_memory=agent_memory,
            lang=lang,
            scoring_version=scoring_version,
            out_path=out_dir / f"run_{idx}.json",
            token_efficient=token_efficient,
        )
        reports.append(rep)

    noise = compute_noise_floor(reports, expected_delta=expected_delta)
    atomic_write_json(out_dir / "noise_floor.json", noise)
    atomic_write_text(out_dir / "NOISE_FLOOR_REPORT.md", render_noise_floor_markdown(noise))
    return noise


def _diagnose_effort_ladders(
    reports: list[dict[str, Any]],
    labels: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group reports by (model, mode, review_depth) and check low -> medium -> high monotonicity."""
    groups: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
    for rep, lbl in zip(reports, labels):
        effort = str(rep.get("reasoning_effort") or "").strip().lower()
        if effort not in _EFFORT_ORDER:
            continue
        key = (
            str(rep.get("model") or "unknown"),
            str(rep.get("mode") or "unknown"),
            str(rep.get("review_depth") or "default"),
        )
        groups.setdefault(key, {}).setdefault(effort, []).append(rep)

    ladders: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    for (model, mode, depth), by_effort in sorted(groups.items()):
        present_efforts = [e for e in _EFFORT_ORDER if e in by_effort]
        if len(present_efforts) < 2:
            continue
        effort_maps = {e: [_extract_ok_tasks(r) for r in by_effort[e]] for e in present_efforts}
        all_maps = [m for mlist in effort_maps.values() for m in mlist]
        shared_ids = sorted(set.intersection(*(set(m.keys()) for m in all_maps))) if all_maps else []

        levels: list[dict[str, Any]] = []
        for e in present_efforts:
            rep_metrics = [_compute_run_metrics([m[tid] for tid in shared_ids]) for m in effort_maps[e]]
            mean_task = sum(float(s["mean_task_percentage"]) for s in rep_metrics) / len(rep_metrics)
            pct_score = sum(float(s["percentage_score"]) for s in rep_metrics) / len(rep_metrics)
            recall_vals = [float(s["blocking_recall"]) for s in rep_metrics if isinstance(s.get("blocking_recall"), (int, float))]
            recall = (sum(recall_vals) / len(recall_vals)) if recall_vals else None
            levels.append(
                {
                    "effort": e,
                    "mean_task_percentage": round(mean_task, 2),
                    "percentage_score": round(pct_score, 2),
                    "blocking_recall": round(recall, 2) if recall is not None else None,
                }
            )

        step_deltas = [
            round(levels[i + 1]["mean_task_percentage"] - levels[i]["mean_task_percentage"], 2)
            for i in range(len(levels) - 1)
        ]
        total_gain = round(levels[-1]["mean_task_percentage"] - levels[0]["mean_task_percentage"], 2)
        monotonic_non_decreasing = all(d >= -0.5 for d in step_deltas)
        scales_with_effort = monotonic_non_decreasing and (
            total_gain > 0.5 or levels[0]["mean_task_percentage"] >= 90.0
        )

        ladder_entry = {
            "model": model,
            "mode": mode,
            "review_depth": depth,
            "shared_task_count": len(shared_ids),
            "levels": levels,
            "step_deltas": step_deltas,
            "total_gain": total_gain,
            "monotonic_non_decreasing": monotonic_non_decreasing,
            "scales_with_effort": scales_with_effort,
        }
        ladders.append(ladder_entry)

        if not scales_with_effort:
            findings.append(
                {
                    "code": "NON_MONOTONIC_EFFORT",
                    "severity": "warn",
                    "report": f"{model} ({mode}/{depth})",
                    "message": (
                        f"Score does not scale cleanly with reasoning effort ({present_efforts}): "
                        f"step_deltas={step_deltas}, total_gain={total_gain:+.2f}%. "
                        "Inspect benchmark validity or ceiling/floor artifacts."
                    ),
                    "evidence": ladder_entry,
                }
            )
    return ladders, findings


def diagnose_review_reports(
    reports: list[dict[str, Any]],
    *,
    labels: list[str] | None = None,
    saturation_ceiling: float = 95.0,
    floor_threshold: float = 5.0,
    localization_floor: float = 0.10,
    max_tie_rate: float = 0.75,
    max_error_rate: float = 0.05,
) -> dict[str, Any]:
    """Run automated baseline diagnostics: floor/ceiling checks, tie/all-fail clusters, effort scaling."""
    if not reports:
        raise ValueError("diagnose_review_reports requires at least 1 report")

    resolved_labels: list[str] = []
    for idx, rep in enumerate(reports):
        if labels and idx < len(labels) and labels[idx]:
            resolved_labels.append(labels[idx])
        else:
            m = rep.get("model") or f"report_{idx + 1}"
            mode = rep.get("mode") or ""
            eff = rep.get("reasoning_effort") or ""
            suffix = "/".join(p for p in (mode, eff) if p)
            resolved_labels.append(f"{m} ({suffix})" if suffix else str(m))

    findings: list[dict[str, Any]] = []
    per_report: list[dict[str, Any]] = []
    ok_maps: list[dict[str, dict[str, Any]]] = []

    held = {
        str(item["task_id"]) for report in reports for item in (report.get("tasks") or [])
        if isinstance(item, dict) and item.get("task_id") and isinstance(item.get("grade"), dict)
        and (not item["grade"].get("score_eligible", True) or item["grade"].get("needs_adjudication"))
    }
    for label, rep in zip(resolved_labels, reports):
        raw_tasks = [t for t in (rep.get("tasks") or []) if isinstance(t, dict)]
        ok_map = {tid: row for tid, row in _extract_ok_tasks(rep).items() if tid not in held}
        ok_maps.append(ok_map)
        metrics = _compute_run_metrics(list(ok_map.values()))
        total_tasks = len(raw_tasks)
        ok_tasks = len(ok_map)
        held_count = sum(str(item.get("task_id")) in held for item in raw_tasks)
        error_tasks = max(0, total_tasks - ok_tasks - held_count)
        error_rate = round(error_tasks / max(1, total_tasks - held_count), 4)

        row = {
            "label": label,
            "total_tasks": total_tasks,
            "ok_tasks": ok_tasks,
            "held_tasks": held_count,
            "error_tasks": error_tasks,
            "error_rate": error_rate,
            **metrics,
        }
        per_report.append(row)

        if error_rate > max_error_rate:
            findings.append(
                {
                    "code": "HIGH_ERROR_RATE",
                    "severity": "error",
                    "report": label,
                    "message": f"Task error/timeout rate {error_rate * 100:.1f}% ({error_tasks}/{total_tasks}) exceeds {max_error_rate * 100:.1f}%.",
                    "evidence": {"error_tasks": error_tasks, "total_tasks": total_tasks, "error_rate": error_rate},
                }
            )
        if ok_tasks > 0 and (
            metrics["percentage_score"] >= saturation_ceiling
            or metrics["mean_task_percentage"] >= saturation_ceiling
        ):
            findings.append(
                {
                    "code": "CEILING_SATURATION",
                    "severity": "warn",
                    "report": label,
                    "message": (
                        f"Score is saturated near ceiling (percentage={metrics['percentage_score']:.1f}%, "
                        f"mean_task={metrics['mean_task_percentage']:.1f}% >= {saturation_ceiling:.1f}%)."
                    ),
                    "evidence": {
                        "percentage_score": metrics["percentage_score"],
                        "mean_task_percentage": metrics["mean_task_percentage"],
                    },
                }
            )
        blocking_total = int(metrics.get("blocking_total") or 0)
        merge_ready_total = int(metrics.get("merge_ready_total") or 0)
        if blocking_total > 0 and metrics["poc_verified_count"] == 0:
            findings.append(
                {
                    "code": "POC_VERIFIED_FLOOR",
                    "severity": "warn",
                    "report": label,
                    "message": f"PoC verified count is 0 across {blocking_total} blocking tasks; check PoC sandbox/env or prompt.",
                    "evidence": {"poc_verified_count": 0, "blocking_total": blocking_total},
                }
            )
        if blocking_total > 0 and metrics["avg_localization_score"] < localization_floor:
            findings.append(
                {
                    "code": "LOCALIZATION_FLOOR",
                    "severity": "warn",
                    "report": label,
                    "message": f"Avg localization score is {metrics['avg_localization_score']:.4f} (< {localization_floor:.2f}); check anchor alignment.",
                    "evidence": {"avg_localization_score": metrics["avg_localization_score"]},
                }
            )
        if blocking_total > 0 and metrics["blocking_recall"] < floor_threshold:
            findings.append(
                {
                    "code": "BLOCKING_RECALL_FLOOR",
                    "severity": "warn",
                    "report": label,
                    "message": f"Blocking recall is {metrics['blocking_recall']:.2f}% (< {floor_threshold:.1f}%).",
                    "evidence": {"blocking_recall": metrics["blocking_recall"]},
                }
            )
        if merge_ready_total > 0 and metrics["false_block_rate"] >= 50.0:
            findings.append(
                {
                    "code": "HIGH_FALSE_BLOCK_RATE",
                    "severity": "warn",
                    "report": label,
                    "message": f"False block rate on merge_ready tasks is {metrics['false_block_rate']:.2f}% (>= 50%).",
                    "evidence": {"false_block_rate": metrics["false_block_rate"]},
                }
            )
        if ok_tasks >= 5 and (
            blocking_total == 0
            or merge_ready_total == 0
            or (min(blocking_total, merge_ready_total) / ok_tasks) < 0.15
        ):
            findings.append(
                {
                    "code": "CLASS_IMBALANCE",
                    "severity": "info",
                    "report": label,
                    "message": f"Class imbalance: {blocking_total} blocking vs {merge_ready_total} merge_ready tasks.",
                    "evidence": {"blocking_total": blocking_total, "merge_ready_total": merge_ready_total},
                }
            )

    all_fail_tasks: list[dict[str, Any]] = []
    all_pass_tasks: list[str] = []
    shared_ids: list[str] = []
    tie_count = 0
    tie_rate = 0.0

    if len(reports) >= 2:
        shared_ids = sorted(set.intersection(*(set(m.keys()) for m in ok_maps))) if ok_maps else []
        for tid in shared_ids:
            preds = []
            sig_set = set()
            all_failed = True
            all_passed = True
            gt_label = "unknown"
            for label, omap in zip(resolved_labels, ok_maps):
                grade = omap[tid].get("grade") or {}
                gt_label = str(grade.get("ground_truth_label") or gt_label)
                dec = str(grade.get("predicted_decision") or "")
                dec_score = float(grade.get("decision_score") or 0.0)
                norm = float(grade.get("normalized_score") or 0.0)
                preds.append({"report": label, "decision": dec, "normalized_score": norm})
                sig_set.add((dec, round(norm, 1)))
                if dec_score > 0.0 and norm > 0.0:
                    all_failed = False
                if norm < 99.9:
                    all_passed = False
            if len(sig_set) == 1:
                tie_count += 1
            if all_failed:
                all_fail_tasks.append(
                    {
                        "task_id": tid,
                        "ground_truth_label": gt_label,
                        "predictions": preds,
                        "route_to_arbitration": True,
                    }
                )
            if all_passed:
                all_pass_tasks.append(tid)

        if shared_ids:
            tie_rate = round(tie_count / len(shared_ids), 4)
            if len(shared_ids) >= 5 and tie_rate > max_tie_rate:
                findings.append(
                    {
                        "code": "HIGH_TIE_RATE",
                        "severity": "warn",
                        "report": "cross-report",
                        "message": f"High tie rate: {tie_count}/{len(shared_ids)} ({tie_rate * 100:.1f}%) shared tasks produced identical verdicts/scores.",
                        "evidence": {"tie_count": tie_count, "shared_count": len(shared_ids), "tie_rate": tie_rate},
                    }
                )
            if len(all_fail_tasks) >= 3 or (len(all_fail_tasks) / len(shared_ids)) >= 0.15:
                findings.append(
                    {
                        "code": "ALL_FAIL_CLUSTER",
                        "severity": "warn",
                        "report": "cross-report",
                        "message": (
                            f"{len(all_fail_tasks)}/{len(shared_ids)} shared tasks failed across all reports; "
                            "route to `review-arbitrate` to check for label noise or grader bugs."
                        ),
                        "evidence": {"all_fail_count": len(all_fail_tasks), "task_ids": [t["task_id"] for t in all_fail_tasks]},
                    }
                )

        recalls = {row["blocking_recall"] for row in per_report if row["blocking_total"] > 0}
        if len(recalls) == 1 and per_report[0]["blocking_total"] > 0 and next(iter(recalls)) < 50.0:
            val = next(iter(recalls))
            findings.append(
                {
                    "code": "FLAT_BLOCKING_RECALL",
                    "severity": "warn",
                    "report": "cross-report",
                    "message": f"Blocking recall is identical ({val:.2f}%) and low across all {len(reports)} reports.",
                    "evidence": {"blocking_recall": val},
                }
            )

    effort_ladders, ladder_findings = _diagnose_effort_ladders(reports, resolved_labels)
    findings.extend(ladder_findings)

    severities = {f["severity"] for f in findings}
    health = "FAIL" if "error" in severities else ("WARN" if "warn" in severities else "HEALTHY")

    recommended_commands: list[str] = []
    if all_fail_tasks:
        recommended_commands.append(
            "stoiceval-live review-arbitrate --packages <PACKAGES_DIR> --report <REPORT_JSON> ..."
        )
    if not effort_ladders:
        recommended_commands.append(
            "stoiceval-live review-diagnose --run-effort-ladder --packages <PACKAGES_DIR> --model <MODEL>"
        )

    return {
        "health": health,
        "report_count": len(reports),
        "shared_task_count": len(shared_ids),
        "tie_count": tie_count,
        "tie_rate": tie_rate,
        "all_fail_count": len(all_fail_tasks),
        "all_pass_count": len(all_pass_tasks),
        "findings": findings,
        "per_report": per_report,
        "effort_ladders": effort_ladders,
        "all_fail_tasks": all_fail_tasks,
        "all_pass_tasks": all_pass_tasks,
        "recommended_commands": recommended_commands,
    }


def render_diagnostics_markdown(diag: dict[str, Any]) -> str:
    """Render automated baseline diagnostics into Markdown."""
    lines = [
        "# Baseline Diagnostics Report",
        "",
        f"- **Health**: `{diag['health']}`",
        f"- **Reports Audited**: {diag['report_count']} | **Shared Tasks**: {diag['shared_task_count']}",
    ]
    if diag["report_count"] >= 2:
        lines.append(
            f"- **Cross-Report Ties**: {diag['tie_count']}/{diag['shared_task_count']} "
            f"({diag['tie_rate'] * 100:.1f}%) | **All-Fail Tasks**: {diag['all_fail_count']} | "
            f"**All-Pass Tasks**: {diag['all_pass_count']}"
        )
    lines.append("")

    findings = diag.get("findings") or []
    lines.append("## Findings")
    lines.append("")
    if findings:
        lines.extend(
            [
                "| Severity | Code | Report | Message |",
                "|---|---|---|---|",
            ]
        )
        for f in findings:
            lines.append(
                f"| `{f['severity']}` | `{f['code']}` | `{f['report']}` | {f['message']} |"
            )
    else:
        lines.append("No diagnostic anomalies detected.")
    lines.append("")

    lines.extend(
        [
            "## Per-Report Metrics",
            "",
            "| Report | OK/Total | Error Rate | Pct Score | Mean Task | Blocking Recall | False Block | PoC Verified | Avg Loc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in diag.get("per_report") or []:
        lines.append(
            f"| `{row['label']}` | {row['ok_tasks']}/{row['total_tasks']} | "
            f"{row['error_rate'] * 100:.1f}% | {row['percentage_score']:.2f}% | "
            f"{row['mean_task_percentage']:.2f}% | {_fmt_pct(row.get('blocking_recall'))} | "
            f"{_fmt_pct(row.get('false_block_rate'))} | {row['poc_verified_count']} | "
            f"{row['avg_localization_score']:.4f} |"
        )
    lines.append("")

    ladders = diag.get("effort_ladders") or []
    if ladders:
        lines.extend(["## Effort-Monotonicity Check", ""])
        for lad in ladders:
            lvl_str = " -> ".join(
                f"{lv['effort']}={lv['mean_task_percentage']:.2f}%" for lv in lad["levels"]
            )
            lines.append(
                f"- `{lad['model']} ({lad['mode']}/{lad['review_depth']})`: {lvl_str} "
                f"(gain={lad['total_gain']:+.2f}%, scales_with_effort={lad['scales_with_effort']})"
            )
        lines.append("")

    all_fail = diag.get("all_fail_tasks") or []
    if all_fail:
        lines.extend(
            [
                "## All-Fail Tasks (Route to Arbitration)",
                "",
                "| Task | GT Label | Predictions |",
                "|---|---|---|",
            ]
        )
        for item in all_fail[:25]:
            pred_str = ", ".join(
                f"{p['report']}: `{p['decision']}` ({p['normalized_score']:.1f}%)"
                for p in item["predictions"]
            )
            lines.append(f"| `{item['task_id']}` | `{item['ground_truth_label']}` | {pred_str} |")
        lines.append("")

    cmds = diag.get("recommended_commands") or []
    if cmds:
        lines.extend(["## Recommended Next Commands", ""])
        for cmd in cmds:
            lines.append(f"- `{cmd}`")
        lines.append("")

    return "\n".join(lines)


def run_effort_ladder_diagnose(
    packages_dir: Path,
    *,
    llm: StructuredLLMProvider,
    model: str,
    efforts: tuple[str, ...] = ("low", "medium", "high"),
    review_depth: str = "auto",
    voter_count: int = 2,
    max_panel_workers: int = 3,
    repo_profiles: dict[str, RepoProfile] | None = None,
    task_ids: list[str] | None = None,
    approved_from: Path | None = None,
    agent_memory: PitfallMemoryStore | None = None,
    verify_poc: bool = True,
    workers: int = 1,
    resume: bool = True,
    token_efficient: bool = False,
    scoring_version: str = "v3",
    lang: str = "en",
    out_dir: Path,
) -> dict[str, Any]:
    """Run an effort ladder (low -> medium -> high) and diagnose benchmark validity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    labels: list[str] = []
    for eff in efforts:
        rep = run_multi_agent_review_eval(
            packages_dir,
            llm=llm,
            model=model,
            effort=eff,
            review_depth=review_depth,
            repo_profiles=repo_profiles,
            voter_count=voter_count,
            max_panel_workers=max_panel_workers,
            task_ids=task_ids,
            verify_poc=verify_poc,
            workers=workers,
            resume=resume,
            approved_from=approved_from,
            agent_memory=agent_memory,
            lang=lang,
            scoring_version=scoring_version,
            out_path=out_dir / f"effort_{eff}.json",
            token_efficient=token_efficient,
        )
        reports.append(rep)
        labels.append(f"{model} ({review_depth}/{eff})")

    diag = diagnose_review_reports(reports, labels=labels)
    atomic_write_json(out_dir / "diagnostics.json", diag)
    atomic_write_text(out_dir / "DIAGNOSTICS_REPORT.md", render_diagnostics_markdown(diag))
    return diag
