"""Paired and stratified-split A/B harness for StoicEval 3-Tier Authoring Dream KB.

Measures the causal lift of external `AuthoringDreamKB` on task authoring across
three orthogonal metrics:
1. Deterministic Gate Yield Rate (first-pass yield & within-budget verified yield)
2. Synthesis Cost per Qualified Output (API tokens & 4090 verification latency)
3. Independent Blind Audit False-Defect Rate (`--skeptic-model` / `review-v6` rejections)
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Callable, Iterable

from stoiceval_live.memory.authoring_dream import AuthoringDreamKB
from stoiceval_live.memory.authoring_tracedance import infer_repo_from_task_id, infer_runner
from stoiceval_live.utils import atomic_write_json, atomic_write_text, sha256_json, utc_now_iso


def exact_mcnemar_p(b_fail_to_pass: int, c_pass_to_fail: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant paired outcomes."""
    n = b_fail_to_pass + c_pass_to_fail
    if n <= 0:
        return 1.0
    k = min(b_fail_to_pass, c_pass_to_fail)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return round(min(1.0, 2.0 * tail), 4)


def exact_fisher_p(a_pass: int, a_fail: int, b_pass: int, b_fail: int) -> float:
    """Two-sided Fisher's exact p-value for 2x2 independent split A/B tables."""
    r1 = a_pass + a_fail
    r2 = b_pass + b_fail
    c1 = a_pass + b_pass
    n = r1 + r2
    if n <= 0:
        return 1.0

    def _hypergeom(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

    p_obs = _hypergeom(a_pass)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_sum = sum(_hypergeom(x) for x in range(lo, hi + 1) if _hypergeom(x) <= p_obs + 1e-12)
    return round(min(1.0, p_sum), 4)


def paired_bootstrap_ci(
    deltas: list[float], *, n_resamples: int = 5000, seed: int = 42, scale: float = 100.0
) -> tuple[float, float]:
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[max(0, int(0.025 * (n_resamples - 1)))]
    hi = means[min(n_resamples - 1, int(0.975 * (n_resamples - 1)))]
    return round(lo * scale, 2), round(hi * scale, 2)


def two_sample_bootstrap_ci(
    ctrl_vals: list[float],
    treat_vals: list[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
    scale: float = 100.0,
) -> tuple[float, float]:
    n0, n1 = len(ctrl_vals), len(treat_vals)
    if n0 == 0 or n1 == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    diffs = sorted(
        (sum(treat_vals[rng.randrange(n1)] for _ in range(n1)) / n1)
        - (sum(ctrl_vals[rng.randrange(n0)] for _ in range(n0)) / n0)
        for _ in range(n_resamples)
    )
    lo = diffs[max(0, int(0.025 * (n_resamples - 1)))]
    hi = diffs[min(n_resamples - 1, int(0.975 * (n_resamples - 1)))]
    return round(lo * scale, 2), round(hi * scale, 2)


def discover_candidates_for_ab(
    *,
    task_dirs: Iterable[Path] = (),
    candidate_jsonls: Iterable[Path] = (),
    modes: tuple[str, ...] = ("a_feature", "b_trap", "probe_type_a"),
) -> list[dict[str, Any]]:
    """Collect candidate synthesis units from assembled L3 `task_dir`s or mined `.jsonl` pools."""
    units: list[dict[str, Any]] = []
    seen: set[str] = set()

    for raw_td in task_dirs:
        td = Path(raw_td)
        meta_path = td / "task.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tid = str(meta.get("task_id") or td.name)
        repo = infer_repo_from_task_id(tid, str(meta.get("repo") or ""))
        runner = infer_runner(repo, str(meta.get("runner") or ""))
        for pr in meta.get("prs") or []:
            if not isinstance(pr, dict):
                continue
            pid = str(pr.get("id") or "")
            cat = str(pr.get("category") or "")
            target_modes: list[str] = []
            if cat == "A_merge":
                for m in ("probe_type_a", "a_feature"):
                    if m in modes:
                        target_modes.append(m)
            elif cat == "B_reject":
                if "b_trap" in modes:
                    target_modes.append("b_trap")
            for mode in target_modes:
                uid = f"{tid}::{pid}::{mode}"
                if uid in seen:
                    continue
                seen.add(uid)
                units.append(
                    {
                        "unit_id": uid,
                        "task_id": tid,
                        "task_dir": str(td),
                        "pr_id": pid,
                        "upstream_pr": pr.get("upstream_pr"),
                        "repo": repo,
                        "runner": runner,
                        "category": cat,
                        "mode": mode,
                        "snapshot_ts": pr.get("snapshot_ts"),
                    }
                )

    for raw_jl in candidate_jsonls:
        jl = Path(raw_jl)
        if not jl.is_file():
            continue
        for idx, line in enumerate(jl.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if not isinstance(row, dict):
                continue
            repo = infer_repo_from_task_id(jl.stem.replace("_", "-"), str(row.get("repo") or ""))
            runner = infer_runner(repo, str(row.get("runner") or ""))
            pr_num = row.get("number") or row.get("upstream_pr") or row.get("pr_number") or idx
            raw_cat = str(row.get("category") or "")
            if raw_cat.startswith("C_"):
                continue
            is_b = raw_cat.startswith("B_") or bool(row.get("fixed_commit") or row.get("defect"))
            cat = raw_cat or ("B_reject" if is_b else "A_merge")
            if is_b:
                target_modes = ["b_trap"] if "b_trap" in modes else []
            else:
                # Default to `a_feature` for mined A candidates unless only `probe_type_a` was requested
                if "a_feature" in modes and "probe_type_a" not in modes:
                    target_modes = ["a_feature"]
                elif "probe_type_a" in modes and "a_feature" not in modes:
                    target_modes = ["probe_type_a"]
                else:
                    target_modes = ["a_feature"] if "a_feature" in modes else [modes[0]]
            for mode in target_modes:
                tid = str(row.get("task_id") or f"cand-{repo.split('/')[-1]}-{pr_num}")
                pid = str(row.get("id") or f"pr-{pr_num}")
                uid = f"{tid}::{pid}::{mode}"
                if uid in seen:
                    continue
                seen.add(uid)
                units.append(
                    {
                        "unit_id": uid,
                        "task_id": tid,
                        "task_dir": row.get("task_dir"),
                        "pr_id": pid,
                        "upstream_pr": pr_num,
                        "repo": repo,
                        "runner": runner,
                        "category": cat,
                        "mode": mode,
                        "snapshot_ts": row.get("snapshot_ts") or row.get("merged_at"),
                    }
                )
    return units


def build_authoring_ab_plan(
    units: list[dict[str, Any]],
    *,
    kb_dir: Path,
    design: str = "paired",
    seed: int = 20261227,
    cutoff_ts: str | None = None,
) -> dict[str, Any]:
    """Create a pre-registered paired or stratified-split A/B assignment plan."""
    if design not in {"paired", "split"}:
        raise ValueError(f"Unsupported A/B design: {design!r} (expected 'paired' or 'split')")
    kb = AuthoringDreamKB(kb_dir)
    snap = kb.load_active_snapshot()
    rng = random.Random(seed)

    ordered = sorted(units, key=lambda u: (str(u["repo"]), str(u["mode"]), str(u["unit_id"])))
    assignments: list[dict[str, Any]] = []

    if design == "paired":
        for u in ordered:
            arm_order = ["control", "treatment"] if rng.random() < 0.5 else ["treatment", "control"]
            assignments.append({**u, "assigned_arms": arm_order})
    else:
        strata: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for u in ordered:
            strata[(str(u["repo"]), str(u["mode"]))].append(u)
        for _, bucket in sorted(strata.items()):
            shuffled = list(bucket)
            rng.shuffle(shuffled)
            # Randomize which arm gets the odd extra item when len(bucket) is odd
            first_arm = "control" if rng.random() < 0.5 else "treatment"
            second_arm = "treatment" if first_arm == "control" else "control"
            for i, u in enumerate(shuffled):
                arm = first_arm if i % 2 == 0 else second_arm
                assignments.append({**u, "assigned_arms": [arm]})
        assignments.sort(key=lambda u: str(u["unit_id"]))

    arm_counts = collections.Counter(arm for a in assignments for arm in a["assigned_arms"])
    plan_core = {
        "schema": "stoiceval.authoring_ab_plan.v1",
        "created_at": utc_now_iso(),
        "design": design,
        "seed": seed,
        "cutoff_ts": cutoff_ts,
        "kb_dir": str(kb_dir),
        "kb_version_id": snap.get("version_id"),
        "kb_snapshot_hash": snap.get("snapshot_hash"),
        "unit_count": len(assignments),
        "trial_counts_by_arm": dict(arm_counts),
        "assignments": assignments,
    }
    plan_core["plan_digest"] = sha256_json(
        {k: plan_core[k] for k in ("design", "seed", "cutoff_ts", "kb_snapshot_hash", "assignments")}
    )
    return plan_core


def _is_effective_yield(trial: dict[str, Any]) -> bool:
    if bool(trial.get("verified")):
        return True
    # For `probe_type_a`, a completed dual-pass clean audit (`audit_complete=True`) is also a valid gate completion.
    if trial.get("mode") == "probe_type_a" and bool(trial.get("audit_complete")):
        return True
    return False


def _is_first_pass_yield(trial: dict[str, Any]) -> bool:
    metrics = trial.get("metrics") if isinstance(trial.get("metrics"), dict) else {}
    if metrics.get("first_pass_verified") is True:
        return True
    attempts = trial.get("attempts") if isinstance(trial.get("attempts"), list) else []
    if attempts and isinstance(attempts[0], dict) and attempts[0].get("verified") is True:
        return True
    return False


def _trial_tokens(trial: dict[str, Any]) -> int:
    metrics = trial.get("metrics") if isinstance(trial.get("metrics"), dict) else {}
    if "total_tokens" in metrics:
        return int(metrics.get("total_tokens") or 0)
    return sum(
        int((a.get("usage") or {}).get("total_tokens") or 0)
        for a in (trial.get("attempts") or [])
        if isinstance(a, dict)
    )


def _trial_verify_sec(trial: dict[str, Any]) -> float:
    metrics = trial.get("metrics") if isinstance(trial.get("metrics"), dict) else {}
    if "verify_elapsed_sec" in metrics:
        return float(metrics.get("verify_elapsed_sec") or 0.0)
    return sum(
        float(a.get("verify_elapsed_sec") or 0.0)
        for a in (trial.get("attempts") or [])
        if isinstance(a, dict)
    )


def _trial_attempts(trial: dict[str, Any]) -> int:
    metrics = trial.get("metrics") if isinstance(trial.get("metrics"), dict) else {}
    if "total_attempts" in metrics:
        return int(metrics.get("total_attempts") or 0)
    return len(trial.get("attempts") or [])


def _summarize_arm(
    trials: list[dict[str, Any]],
    skeptic_map: dict[tuple[str, str], dict[str, Any]],
    arm: str,
) -> dict[str, Any]:
    n = len(trials)
    if n == 0:
        return {
            "trials": 0,
            "poc_verified_count": 0,
            "poc_verified_rate": 0.0,
            "effective_yield_count": 0,
            "effective_yield_rate": 0.0,
            "first_pass_count": 0,
            "first_pass_rate": 0.0,
            "escalation_rate": 0.0,
            "total_tokens": 0,
            "mean_tokens_per_trial": 0.0,
            "median_tokens_per_trial": 0.0,
            "tokens_per_qualified_unit": None,
            "total_verify_sec": 0.0,
            "mean_verify_sec_per_trial": 0.0,
            "median_verify_sec_per_trial": 0.0,
            "verify_sec_per_qualified_unit": None,
            "mean_attempts": 0.0,
            "blind_audited_count": 0,
            "blind_false_defect_count": 0,
            "blind_false_defect_rate": None,
        }

    poc_verified = sum(1 for t in trials if bool(t.get("verified")))
    eff_yield = sum(1 for t in trials if _is_effective_yield(t))
    first_pass = sum(1 for t in trials if _is_first_pass_yield(t))
    escalated = sum(1 for t in trials if bool(t.get("escalated")))
    tok_list = [_trial_tokens(t) for t in trials]
    ver_list = [_trial_verify_sec(t) for t in trials]
    att_list = [_trial_attempts(t) for t in trials]

    tot_tok = sum(tok_list)
    tot_ver = round(sum(ver_list), 4)

    audited = 0
    false_defects = 0
    for t in trials:
        uid = str(t.get("unit_id") or f"{t.get('task_id')}::{t.get('pr_id')}::{t.get('mode')}")
        sk = skeptic_map.get((uid, arm))
        if sk is not None:
            audited += 1
            if bool(sk.get("false_defect")):
                false_defects += 1

    return {
        "trials": n,
        "poc_verified_count": poc_verified,
        "poc_verified_rate": round(100.0 * poc_verified / n, 2),
        "effective_yield_count": eff_yield,
        "effective_yield_rate": round(100.0 * eff_yield / n, 2),
        "first_pass_count": first_pass,
        "first_pass_rate": round(100.0 * first_pass / n, 2),
        "escalation_rate": round(100.0 * escalated / n, 2),
        "total_tokens": tot_tok,
        "mean_tokens_per_trial": round(tot_tok / n, 1),
        "median_tokens_per_trial": round(float(statistics.median(tok_list)), 1),
        "tokens_per_qualified_unit": round(tot_tok / eff_yield, 1) if eff_yield > 0 else None,
        "total_verify_sec": tot_ver,
        "mean_verify_sec_per_trial": round(tot_ver / n, 3),
        "median_verify_sec_per_trial": round(float(statistics.median(ver_list)), 3),
        "verify_sec_per_qualified_unit": round(tot_ver / eff_yield, 3) if eff_yield > 0 else None,
        "mean_attempts": round(sum(att_list) / n, 2),
        "blind_audited_count": audited,
        "blind_false_defect_count": false_defects,
        "blind_false_defect_rate": round(100.0 * false_defects / audited, 2) if audited > 0 else None,
    }


def evaluate_authoring_ab(
    *,
    control_trials: list[dict[str, Any]],
    treatment_trials: list[dict[str, Any]],
    design: str = "paired",
    skeptic_verdicts: list[dict[str, Any]] | None = None,
    kb_dir: Path | None = None,
    record_kb_feedback: bool = False,
) -> dict[str, Any]:
    """Evaluate Control vs With-Authoring-KB trials across Yield, Cost, and False-Defect Rate."""
    skeptic_map: dict[tuple[str, str], dict[str, Any]] = {}
    for sv in skeptic_verdicts or []:
        if not isinstance(sv, dict):
            continue
        uid = str(sv.get("unit_id") or f"{sv.get('task_id')}::{sv.get('pr_id')}::{sv.get('mode')}")
        arm = str(sv.get("arm") or "treatment")
        skeptic_map[(uid, arm)] = sv

    def _uid(t: dict[str, Any]) -> str:
        return str(t.get("unit_id") or f"{t.get('task_id')}::{t.get('pr_id')}::{t.get('mode')}")

    ctrl_by_uid = {_uid(t): {**t, "unit_id": _uid(t)} for t in control_trials}
    treat_by_uid = {_uid(t): {**t, "unit_id": _uid(t)} for t in treatment_trials}

    if design == "paired":
        shared_uids = sorted(set(ctrl_by_uid) & set(treat_by_uid))
        c_list = [ctrl_by_uid[u] for u in shared_uids]
        t_list = [treat_by_uid[u] for u in shared_uids]
    else:
        c_list = [ctrl_by_uid[u] for u in sorted(ctrl_by_uid)]
        t_list = [treat_by_uid[u] for u in sorted(treat_by_uid)]

    ctrl_stats = _summarize_arm(c_list, skeptic_map, "control")
    treat_stats = _summarize_arm(t_list, skeptic_map, "treatment")

    # Statistical comparison on Effective Gate Yield & First-Pass Yield
    if design == "paired":
        rescued = sum(
            1 for c, t in zip(c_list, t_list) if (not _is_effective_yield(c)) and _is_effective_yield(t)
        )
        regressed = sum(
            1 for c, t in zip(c_list, t_list) if _is_effective_yield(c) and (not _is_effective_yield(t))
        )
        fp_rescued = sum(
            1 for c, t in zip(c_list, t_list) if (not _is_first_pass_yield(c)) and _is_first_pass_yield(t)
        )
        fp_regressed = sum(
            1 for c, t in zip(c_list, t_list) if _is_first_pass_yield(c) and (not _is_first_pass_yield(t))
        )
        yield_deltas = [
            float(_is_effective_yield(t)) - float(_is_effective_yield(c)) for c, t in zip(c_list, t_list)
        ]
        fp_deltas = [
            float(_is_first_pass_yield(t)) - float(_is_first_pass_yield(c)) for c, t in zip(c_list, t_list)
        ]
        ci_lo, ci_hi = paired_bootstrap_ci(yield_deltas)
        fp_ci_lo, fp_ci_hi = paired_bootstrap_ci(fp_deltas)
        p_val = exact_mcnemar_p(rescued, regressed)
        fp_p_val = exact_mcnemar_p(fp_rescued, fp_regressed)
        stat_test = "exact_mcnemar"
    else:
        rescued = None
        regressed = None
        fp_rescued = None
        fp_regressed = None
        c_y = [float(_is_effective_yield(c)) for c in c_list]
        t_y = [float(_is_effective_yield(t)) for t in t_list]
        c_fp = [float(_is_first_pass_yield(c)) for c in c_list]
        t_fp = [float(_is_first_pass_yield(t)) for t in t_list]
        ci_lo, ci_hi = two_sample_bootstrap_ci(c_y, t_y)
        fp_ci_lo, fp_ci_hi = two_sample_bootstrap_ci(c_fp, t_fp)
        p_val = exact_fisher_p(
            treat_stats["effective_yield_count"],
            treat_stats["trials"] - treat_stats["effective_yield_count"],
            ctrl_stats["effective_yield_count"],
            ctrl_stats["trials"] - ctrl_stats["effective_yield_count"],
        )
        fp_p_val = exact_fisher_p(
            treat_stats["first_pass_count"],
            treat_stats["trials"] - treat_stats["first_pass_count"],
            ctrl_stats["first_pass_count"],
            ctrl_stats["trials"] - ctrl_stats["first_pass_count"],
        )
        stat_test = "exact_fisher"

    # Per-repo breakdown
    repos = sorted({str(x.get("repo") or "*") for x in (*c_list, *t_list)})
    by_repo: dict[str, Any] = {}
    for r in repos:
        rc = [x for x in c_list if str(x.get("repo") or "*") == r]
        rt = [x for x in t_list if str(x.get("repo") or "*") == r]
        by_repo[r] = {
            "control": _summarize_arm(rc, skeptic_map, "control"),
            "treatment": _summarize_arm(rt, skeptic_map, "treatment"),
        }

    feedback_summary: dict[str, Any] | None = None
    if record_kb_feedback and kb_dir is not None:
        kb = AuthoringDreamKB(kb_dir)
        snap_rules = (kb.load_active_snapshot().get("rules") or {})
        updated_total = 0
        stale_all: set[str] = set()
        for t in t_list:
            kb_info = t.get("authoring_kb") if isinstance(t.get("authoring_kb"), dict) else {}
            rids = kb_info.get("rule_ids") or []
            if not rids:
                continue
            sk = skeptic_map.get((t["unit_id"], "treatment")) or {}
            t_mode = str(t.get("mode") or "")
            t_status = str(t.get("status") or "")
            is_yield = _is_effective_yield(t)
            # Clean probe_type_a audits and valid early-abstains are neutral/protective, not failed PoC syntheses
            if not sk.get("false_defect") and (
                (t_mode == "probe_type_a" and not is_yield)
                or t_status == "candidate_dropped_non_blocking"
            ):
                continue
            violated_ids: list[str] = []
            if sk.get("false_defect"):
                sk_blob = f"{sk.get('source', '')} {sk.get('violation_kind', '')} {sk.get('reason', '')}".lower()
                for rid in rids:
                    aid = str((snap_rules.get(rid) or {}).get("anchor_id") or "")
                    if "persists_after_fix" in sk_blob and aid == "persists-after-fix-non-target":
                        violated_ids.append(rid)
                    elif any(tok in sk_blob for tok in ("whitebox", "private", "__new__", "monkeypatch", "internal")) and aid == "internal-whitebox-coupling":
                        violated_ids.append(rid)
            fb = kb.record_outcome(
                rids,
                verified=is_yield,
                first_pass=_is_first_pass_yield(t),
                skeptic_rejected=bool(sk.get("false_defect")),
                violated_rule_ids=violated_ids or None,
            )
            updated_total += int(fb.get("updated") or 0)
            stale_all.update(fb.get("newly_stale") or [])
        feedback_summary = {"rule_updates": updated_total, "newly_stale_rules": sorted(stale_all)}

    c_tpq = ctrl_stats["tokens_per_qualified_unit"]
    t_tpq = treat_stats["tokens_per_qualified_unit"]
    tok_per_qual_delta_pct = (
        round(100.0 * (t_tpq - c_tpq) / c_tpq, 2)
        if (c_tpq is not None and c_tpq > 0 and t_tpq is not None)
        else None
    )
    c_vpq = ctrl_stats["verify_sec_per_qualified_unit"]
    t_vpq = treat_stats["verify_sec_per_qualified_unit"]
    ver_per_qual_delta_pct = (
        round(100.0 * (t_vpq - c_vpq) / c_vpq, 2)
        if (c_vpq is not None and c_vpq > 0 and t_vpq is not None)
        else None
    )

    return {
        "schema": "stoiceval.authoring_ab_report.v1",
        "evaluated_at": utc_now_iso(),
        "design": design,
        "statistical_test": stat_test,
        "control": ctrl_stats,
        "treatment": treat_stats,
        "comparison": {
            "effective_yield_delta_pp": round(
                treat_stats["effective_yield_rate"] - ctrl_stats["effective_yield_rate"], 2
            ),
            "effective_yield_ci95_pp": [ci_lo, ci_hi],
            "effective_yield_p_value": p_val,
            "rescued_fail_to_pass": rescued,
            "regressed_pass_to_fail": regressed,
            "first_pass_delta_pp": round(
                treat_stats["first_pass_rate"] - ctrl_stats["first_pass_rate"], 2
            ),
            "first_pass_ci95_pp": [fp_ci_lo, fp_ci_hi],
            "first_pass_p_value": fp_p_val,
            "first_pass_rescued": fp_rescued,
            "first_pass_regressed": fp_regressed,
            "tokens_per_qualified_delta_pct": tok_per_qual_delta_pct,
            "verify_sec_per_qualified_delta_pct": ver_per_qual_delta_pct,
            "blind_false_defect_delta_pp": (
                round(treat_stats["blind_false_defect_rate"] - ctrl_stats["blind_false_defect_rate"], 2)
                if (
                    ctrl_stats["blind_false_defect_rate"] is not None
                    and treat_stats["blind_false_defect_rate"] is not None
                )
                else None
            ),
        },
        "by_repo": by_repo,
        "kb_feedback": feedback_summary,
    }


def run_authoring_ab_trials(
    plan: dict[str, Any],
    *,
    out_dir: Path,
    runner_fn: Callable[[dict[str, Any], str, Path | None, str | None], dict[str, Any]],
    skeptic_verdicts: list[dict[str, Any]] | None = None,
    record_kb_feedback: bool = False,
) -> dict[str, Any]:
    """Execute A/B trials with per-unit checkpointing and evaluate the resulting metrics."""
    out_dir = Path(out_dir)
    trials_dir = out_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "ab_plan.json", plan)

    kb_dir = Path(plan["kb_dir"])
    cutoff_ts = plan.get("cutoff_ts")
    control_trials: list[dict[str, Any]] = []
    treatment_trials: list[dict[str, Any]] = []

    for unit in plan.get("assignments") or []:
        uid = str(unit["unit_id"])
        safe_uid = uid.replace("/", "_").replace(":", "_")
        for arm in unit.get("assigned_arms") or []:
            ckpt = trials_dir / f"{safe_uid}__{arm}.json"
            if ckpt.is_file():
                rec = json.loads(ckpt.read_text(encoding="utf-8"))
            else:
                res = runner_fn(
                    unit,
                    arm,
                    kb_dir if arm == "treatment" else None,
                    cutoff_ts,
                )
                rec = {
                    **res,
                    "unit_id": uid,
                    "task_id": unit.get("task_id"),
                    "pr_id": unit.get("pr_id"),
                    "repo": unit.get("repo"),
                    "runner": unit.get("runner"),
                    "mode": unit.get("mode"),
                    "arm": arm,
                }
                atomic_write_json(ckpt, rec)
            if arm == "control":
                control_trials.append(rec)
            else:
                treatment_trials.append(rec)

    report = evaluate_authoring_ab(
        control_trials=control_trials,
        treatment_trials=treatment_trials,
        design=str(plan.get("design") or "paired"),
        skeptic_verdicts=skeptic_verdicts,
        kb_dir=kb_dir,
        record_kb_feedback=record_kb_feedback,
    )
    atomic_write_json(out_dir / "ab_summary.json", report)
    atomic_write_text(out_dir / "ab_report.md", render_authoring_ab_markdown(report))
    return report


def render_authoring_ab_markdown(report: dict[str, Any]) -> str:
    c = report["control"]
    t = report["treatment"]
    cmp_row = report["comparison"]
    design = report["design"]
    stat = report["statistical_test"]

    def _fmt_opt(val: Any, suffix: str = "") -> str:
        return "N/A" if val is None else f"{val}{suffix}"

    disc_str = (
        f"+{cmp_row['rescued_fail_to_pass']} / -{cmp_row['regressed_pass_to_fail']}"
        if cmp_row["rescued_fail_to_pass"] is not None
        else "split-design"
    )
    lines = [
        f"# StoicEval Authoring Dream KB A/B Report (`{design}`)",
        "",
        f"- **Evaluated At**: `{report.get('evaluated_at')}`",
        f"- **Statistical Test**: `{stat}`",
        "",
        "## 1. Primary Metrics (Control vs With-Authoring-KB)",
        "",
        "| Arm | Trials | First-Pass Yield | Budget Gate Yield | Rescued / Regressed | Tokens / Qualified Task | Verify Time / Qualified Task | Blind False-Defect Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| `Control` | {c['trials']} | {c['first_pass_count']}/{c['trials']} ({c['first_pass_rate']}%) | "
            f"{c['effective_yield_count']}/{c['trials']} ({c['effective_yield_rate']}%) | — | "
            f"{_fmt_opt(c['tokens_per_qualified_unit'])} | {_fmt_opt(c['verify_sec_per_qualified_unit'], 's')} | "
            f"{_fmt_opt(c['blind_false_defect_rate'], '%')} ({c['blind_false_defect_count']}/{c['blind_audited_count']}) |"
        ),
        (
            f"| `With-Authoring-KB` | {t['trials']} | {t['first_pass_count']}/{t['trials']} ({t['first_pass_rate']}%) | "
            f"{t['effective_yield_count']}/{t['trials']} ({t['effective_yield_rate']}%) | {disc_str} | "
            f"{_fmt_opt(t['tokens_per_qualified_unit'])} | {_fmt_opt(t['verify_sec_per_qualified_unit'], 's')} | "
            f"{_fmt_opt(t['blind_false_defect_rate'], '%')} ({t['blind_false_defect_count']}/{t['blind_audited_count']}) |"
        ),
        "",
        "## 2. Deltas & Confidence Intervals",
        "",
        f"- **Budget Gate Yield Delta**: `{cmp_row['effective_yield_delta_pp']:+.2f}pp` (95% CI `{cmp_row['effective_yield_ci95_pp']}`, `p={cmp_row['effective_yield_p_value']:.4f}`)",
        f"- **First-Pass Yield Delta**: `{cmp_row['first_pass_delta_pp']:+.2f}pp` (95% CI `{cmp_row['first_pass_ci95_pp']}`, `p={cmp_row['first_pass_p_value']:.4f}`)",
        f"- **Tokens per Qualified Task Delta**: `{_fmt_opt(cmp_row['tokens_per_qualified_delta_pct'], '%')}`",
        f"- **4090 Verify Time per Qualified Task Delta**: `{_fmt_opt(cmp_row['verify_sec_per_qualified_delta_pct'], '%')}`",
        f"- **Blind Audit False-Defect Delta**: `{_fmt_opt(cmp_row['blind_false_defect_delta_pp'], 'pp')}`",
        "",
        "## 3. Per-Repository Breakdown",
        "",
        "| Repository | Ctrl Yield | KB Yield | Ctrl First-Pass | KB First-Pass | Ctrl Mean Tokens | KB Mean Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for repo, row in sorted((report.get("by_repo") or {}).items()):
        rc = row["control"]
        rt = row["treatment"]
        lines.append(
            f"| `{repo}` | {rc['effective_yield_count']}/{rc['trials']} ({rc['effective_yield_rate']}%) | "
            f"{rt['effective_yield_count']}/{rt['trials']} ({rt['effective_yield_rate']}%) | "
            f"{rc['first_pass_rate']}% | {rt['first_pass_rate']}% | "
            f"{rc['mean_tokens_per_trial']} | {rt['mean_tokens_per_trial']} |"
        )
    lines.append("")
    return "\n".join(lines)
