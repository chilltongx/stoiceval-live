"""Temporal Train/Test splitting and holdout promotion/rollback gating for PitfallMemoryStore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stoiceval_live.engine.review_release import select_review_tasks
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore, check_pitfall_hygiene
from stoiceval_live.runtime.review_grader import ReviewGrade, summarize_review_grades
from stoiceval_live.utils import utc_now_iso

_GRADE_FIELDS = frozenset(ReviewGrade.__dataclass_fields__.keys())


def _extract_ok_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in report.get("tasks") or []:
        if (
            isinstance(item, dict)
            and item.get("task_id")
            and item.get("status") == "ok"
            and isinstance(item.get("grade"), dict)
            and item["grade"].get("score_eligible", True)
        ):
            out[str(item["task_id"])] = item
    return out


def _summarize_shared(base_map: dict[str, dict[str, Any]], cand_map: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], int]:
    shared_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not shared_ids:
        empty = summarize_review_grades([])
        return empty, empty, 0
    b_grades = [
        ReviewGrade(**{k: v for k, v in base_map[tid]["grade"].items() if k in _GRADE_FIELDS})
        for tid in shared_ids
    ]
    c_grades = [
        ReviewGrade(**{k: v for k, v in cand_map[tid]["grade"].items() if k in _GRADE_FIELDS})
        for tid in shared_ids
    ]
    b_pocs = [base_map[tid].get("poc_detail") for tid in shared_ids]
    c_pocs = [cand_map[tid].get("poc_detail") for tid in shared_ids]
    return (
        summarize_review_grades(b_grades, poc_details=b_pocs),
        summarize_review_grades(c_grades, poc_details=c_pocs),
        len(shared_ids),
    )


def split_packages_temporally(
    packages_dir: Path,
    *,
    train_ratio: float = 0.7,
    cutoff_ts: str | None = None,
    stratify_by_repo: bool = False,
    approved_from: Path | None = None,
) -> dict[str, Any]:
    """Split review packages chronologically into Train and Holdout Test sets.

    Groups tasks by `(repo, pr_number)` so before/after-fix pairs and multiple snapshots
    of the same PR never split across Train and Test.
    """
    tasks, _, _ = select_review_tasks(packages_dir, approved_from)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    missing_ts_tasks: list[str] = []

    for entry in tasks:
        tid = str(entry["task_id"])
        pkg_dir = Path(entry.get("package_dir") or (packages_dir / tid))
        if not pkg_dir.is_dir():
            pkg_dir = packages_dir / tid
        gt_path = pkg_dir / "ground_truth.json"
        gt: dict[str, Any] = {}
        if gt_path.is_file():
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
        repo = str(gt.get("repo") or entry.get("repo") or "unknown").strip().lower()
        pr_num = gt.get("pr_number") if gt.get("pr_number") is not None else entry.get("pr_number")
        pr_key = str(pr_num) if pr_num is not None else tid
        snap_ts = str(gt.get("snapshot_ts") or entry.get("snapshot_ts") or "").strip()
        if not snap_ts:
            missing_ts_tasks.append(tid)

        gkey = (repo, pr_key)
        if gkey not in groups:
            groups[gkey] = {
                "repo": repo,
                "pr_key": pr_key,
                "ts": snap_ts,
                "task_ids": [],
            }
        groups[gkey]["task_ids"].append(tid)
        if snap_ts and (not groups[gkey]["ts"] or snap_ts < groups[gkey]["ts"]):
            groups[gkey]["ts"] = snap_ts

    all_groups = list(groups.values())
    train_groups: list[dict[str, Any]] = []
    test_groups: list[dict[str, Any]] = []
    resolved_cutoff = cutoff_ts

    def _split_bucket(bucket: list[dict[str, Any]], explicit_cutoff: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
        ordered = sorted(bucket, key=lambda g: (g["ts"], g["repo"], g["pr_key"]))
        if not ordered:
            return [], [], explicit_cutoff
        if explicit_cutoff:
            tr = [g for g in ordered if g["ts"] < explicit_cutoff]
            te = [g for g in ordered if g["ts"] >= explicit_cutoff]
            return tr, te, explicit_cutoff
        if len(ordered) == 1:
            return ordered, [], None
        k = max(1, min(len(ordered) - 1, int(round(len(ordered) * train_ratio))))
        return ordered[:k], ordered[k:], ordered[k]["ts"]

    if stratify_by_repo:
        by_repo_buckets: dict[str, list[dict[str, Any]]] = {}
        for g in all_groups:
            by_repo_buckets.setdefault(g["repo"], []).append(g)
        cutoffs: list[str] = []
        for repo_name in sorted(by_repo_buckets):
            tr, te, c = _split_bucket(by_repo_buckets[repo_name], cutoff_ts)
            train_groups.extend(tr)
            test_groups.extend(te)
            if c:
                cutoffs.append(c)
        if not resolved_cutoff and cutoffs:
            resolved_cutoff = max(cutoffs)
    else:
        train_groups, test_groups, resolved_cutoff = _split_bucket(all_groups, cutoff_ts)

    train_task_ids = sorted(tid for g in train_groups for tid in g["task_ids"])
    test_task_ids = sorted(tid for g in test_groups for tid in g["task_ids"])

    train_prs = {(g["repo"], g["pr_key"]) for g in train_groups}
    test_prs = {(g["repo"], g["pr_key"]) for g in test_groups}
    leaked_prs = sorted(f"{r}#{p}" for (r, p) in (train_prs & test_prs))

    by_repo: dict[str, dict[str, int]] = {}
    for g in train_groups:
        by_repo.setdefault(g["repo"], {"train_tasks": 0, "test_tasks": 0})
        by_repo[g["repo"]]["train_tasks"] += len(g["task_ids"])
    for g in test_groups:
        by_repo.setdefault(g["repo"], {"train_tasks": 0, "test_tasks": 0})
        by_repo[g["repo"]]["test_tasks"] += len(g["task_ids"])

    return {
        "cutoff_ts": resolved_cutoff,
        "train_ratio": train_ratio,
        "stratify_by_repo": stratify_by_repo,
        "train_count": len(train_task_ids),
        "test_count": len(test_task_ids),
        "train_task_ids": train_task_ids,
        "test_task_ids": test_task_ids,
        "by_repo": by_repo,
        "leaked_prs": leaked_prs,
        "missing_ts_tasks": sorted(missing_ts_tasks),
    }


def evaluate_memory_promotion(
    *,
    memory: PitfallMemoryStore,
    candidate_fact_ids: list[str] | None,
    baseline_train_report: dict[str, Any],
    candidate_train_report: dict[str, Any],
    baseline_test_report: dict[str, Any],
    candidate_test_report: dict[str, Any],
    tolerance: float = 0.01,
    require_both_positive: bool = True,
    noise_floor_mde: float | None = None,
    strict_noise_gate: bool = False,
    apply: bool = True,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Decide PROMOTE or ROLLBACK for candidate pitfall facts using Train + Holdout Test reports."""
    snap = memory.load_snapshot()
    facts = snap.get("facts") or {}
    if candidate_fact_ids:
        target_ids = list(candidate_fact_ids)
    else:
        target_ids = sorted(
            fid for fid, f in facts.items() if f.get("status") == "candidate"
        )

    hygiene_failures: list[dict[str, Any]] = []
    for fid in target_ids:
        f = facts.get(fid)
        if f is None:
            hygiene_failures.append({"fact_id": fid, "violations": ["fact_not_found"]})
            continue
        viols = check_pitfall_hygiene(
            str(f.get("statement") or ""),
            source_task_id=str(f.get("source_task_id") or ""),
            source_pr=f.get("source_pr"),
            source_paths=f.get("path_prefixes") or (),
        )
        if viols:
            hygiene_failures.append({"fact_id": fid, "violations": viols})

    b_tr, c_tr, n_tr = _summarize_shared(
        _extract_ok_map(baseline_train_report), _extract_ok_map(candidate_train_report)
    )
    b_te, c_te, n_te = _summarize_shared(
        _extract_ok_map(baseline_test_report), _extract_ok_map(candidate_test_report)
    )

    train_delta = round(float(c_tr["mean_task_percentage"]) - float(b_tr["mean_task_percentage"]), 2)
    test_delta = round(float(c_te["mean_task_percentage"]) - float(b_te["mean_task_percentage"]), 2)

    if hygiene_failures:
        decision = "ROLLBACK"
        reason = "hygiene_violation"
    elif train_delta < -tolerance or test_delta < -tolerance:
        decision = "ROLLBACK"
        reason = "regression"
    elif train_delta > tolerance and test_delta <= tolerance:
        if require_both_positive:
            decision = "ROLLBACK"
            reason = "suspected_overfitting_train_up_test_flat"
        else:
            decision = "PROMOTE"
            reason = "non_regression"
    elif train_delta > tolerance and test_delta > tolerance:
        if strict_noise_gate and noise_floor_mde is not None and test_delta <= noise_floor_mde:
            decision = "ROLLBACK"
            reason = "below_noise_floor"
        else:
            decision = "PROMOTE"
            reason = "dual_improvement"
    elif test_delta > tolerance and train_delta >= -tolerance:
        decision = "PROMOTE"
        reason = "holdout_improvement"
    else:
        decision = "ROLLBACK"
        reason = "no_effect"

    metrics_payload = {
        "train_shared": n_tr,
        "test_shared": n_te,
        "train_delta": train_delta,
        "test_delta": test_delta,
        "baseline_train_mean": b_tr["mean_task_percentage"],
        "candidate_train_mean": c_tr["mean_task_percentage"],
        "baseline_test_mean": b_te["mean_task_percentage"],
        "candidate_test_mean": c_te["mean_task_percentage"],
    }

    applied_actions: list[dict[str, str]] = []
    if apply:
        for fid in target_ids:
            if fid not in facts:
                continue
            if decision == "PROMOTE":
                memory.promote_fact(fid, reason=reason, metrics=metrics_payload, check_hygiene=True)
                applied_actions.append({"fact_id": fid, "action": "promote"})
            else:
                memory.rollback_fact(fid, reason=reason, metrics=metrics_payload)
                applied_actions.append({"fact_id": fid, "action": "rollback"})

    result = {
        "ts": utc_now_iso(),
        "decision": decision,
        "reason": reason,
        "candidate_fact_ids": target_ids,
        "hygiene_passed": len(hygiene_failures) == 0,
        "hygiene_failures": hygiene_failures,
        "train": {
            "shared_count": n_tr,
            "baseline_mean": b_tr["mean_task_percentage"],
            "candidate_mean": c_tr["mean_task_percentage"],
            "delta": train_delta,
        },
        "test": {
            "shared_count": n_te,
            "baseline_mean": b_te["mean_task_percentage"],
            "candidate_mean": c_te["mean_task_percentage"],
            "delta": test_delta,
        },
        "applied": apply,
        "applied_actions": applied_actions,
    }

    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")

    return result


def render_memory_gate_markdown(result: dict[str, Any]) -> str:
    """Render a concise Markdown summary of a PitfallMemory promotion/rollback decision."""
    tr = result["train"]
    te = result["test"]
    lines = [
        "# Pitfall Memory Promotion Gate",
        "",
        f"- **Decision**: `{result['decision']}` (`{result['reason']}`)",
        f"- **Candidate Facts**: {result['candidate_fact_ids']}",
        f"- **Hygiene Check**: {'PASSED' if result['hygiene_passed'] else 'FAILED'}",
        f"- **Applied**: {result['applied']}",
        "",
        "| Split | Shared Tasks | Baseline Mean | Candidate Mean | Delta |",
        "|---|---:|---:|---:|---:|",
        f"| Train | {tr['shared_count']} | {tr['baseline_mean']:.2f}% | {tr['candidate_mean']:.2f}% | {tr['delta']:+.2f}% |",
        f"| Holdout Test | {te['shared_count']} | {te['baseline_mean']:.2f}% | {te['candidate_mean']:.2f}% | {te['delta']:+.2f}% |",
        "",
    ]
    if result.get("hygiene_failures"):
        lines.extend(["## Hygiene Violations", ""])
        for hf in result["hygiene_failures"]:
            lines.append(f"- `{hf['fact_id']}`: {', '.join(hf['violations'])}")
        lines.append("")
    return "\n".join(lines)
