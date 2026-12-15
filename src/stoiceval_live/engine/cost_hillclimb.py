"""Cost-optimization hillclimbing, USD pricing, experiment ledger, and Pareto frontier analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable

from stoiceval_live.adapters.llm import StructuredLLMProvider
from stoiceval_live.config import RepoProfile
from stoiceval_live.engine.memory_gate import split_packages_temporally
from stoiceval_live.engine.review_pipeline import run_multi_agent_review_eval
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.runtime.review_grader import ReviewGrade, summarize_review_grades
from stoiceval_live.utils import atomic_write_json, atomic_write_text, utc_now_iso

_GRADE_FIELDS = frozenset(ReviewGrade.__dataclass_fields__.keys())

EFFORT_LADDER: tuple[str, ...] = ("high", "medium", "low")
DEPTH_LADDER: tuple[str, ...] = ("deep", "standard", "auto", "quick")

DEFAULT_PRICING_PER_M: dict[str, dict[str, float]] = {
    "gpt-4.1": {"input": 2.0, "cached_input": 0.5, "output": 8.0},
    "gpt-4.1-mini": {"input": 0.4, "cached_input": 0.1, "output": 1.6},
    "gpt-4.1-nano": {"input": 0.1, "cached_input": 0.025, "output": 0.4},
    "gpt-4o": {"input": 2.5, "cached_input": 1.25, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.6},
    "o3": {"input": 2.0, "cached_input": 0.5, "output": 8.0},
    "o4-mini": {"input": 1.1, "cached_input": 0.275, "output": 4.4},
    "claude-opus": {"input": 15.0, "cached_input": 1.5, "output": 75.0},
    "claude-sonnet": {"input": 3.0, "cached_input": 0.3, "output": 15.0},
    "claude-haiku": {"input": 0.8, "cached_input": 0.08, "output": 4.0},
    "gemini-2.5-pro": {"input": 1.25, "cached_input": 0.31, "output": 10.0},
    "gemini-2.5-flash": {"input": 0.15, "cached_input": 0.0375, "output": 0.6},
}


def load_pricing_table(
    pricing_path: Path | None = None,
    *,
    input_per_m: float | None = None,
    output_per_m: float | None = None,
    cached_input_per_m: float | None = None,
) -> dict[str, dict[str, float]]:
    """Load default + JSON pricing table, with optional CLI wildcard override."""
    table = {k: dict(v) for k, v in DEFAULT_PRICING_PER_M.items()}
    if pricing_path is not None and pricing_path.is_file():
        raw = json.loads(pricing_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for model_key, entry in raw.items():
                if isinstance(entry, dict):
                    inp = float(entry.get("input", 0.0))
                    out = float(entry.get("output", inp))
                    cached = float(entry.get("cached_input", inp))
                    table[str(model_key).lower()] = {
                        "input": inp,
                        "cached_input": cached,
                        "output": out,
                    }
    if input_per_m is not None or output_per_m is not None:
        inp = float(input_per_m if input_per_m is not None else 0.0)
        out = float(output_per_m if output_per_m is not None else inp)
        cached = float(cached_input_per_m if cached_input_per_m is not None else inp)
        table["*"] = {"input": inp, "cached_input": cached, "output": out}
    return table


def resolve_model_pricing(
    model: str,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, float] | None, str]:
    """Resolve USD/1M pricing by exact match -> longest prefix -> wildcard '*' -> unknown."""
    table = pricing_table if pricing_table is not None else DEFAULT_PRICING_PER_M
    norm = (model or "").strip().lower()
    if norm and norm in table:
        return table[norm], f"exact:{norm}"
    best_key = ""
    for key in table:
        if key == "*":
            continue
        k = key.lower()
        if norm.startswith(k) and len(k) > len(best_key):
            best_key = key
    if best_key:
        return table[best_key], f"prefix:{best_key}"
    if "*" in table:
        return table["*"], "override:*"
    return None, "unknown_tokens_only"


def _extract_token_breakdown(usage: Any) -> tuple[int, int, int, int]:
    """Return `(prompt_tokens, completion_tokens, cached_tokens, total_tokens)`."""
    if not isinstance(usage, dict):
        return 0, 0, 0, 0

    def _int(val: Any) -> int:
        return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0

    p = _int(usage.get("prompt_tokens"))
    c = _int(usage.get("completion_tokens"))
    cached = _int(usage.get("cached_tokens"))
    if cached == 0 and isinstance(usage.get("prompt_tokens_details"), dict):
        cached = _int(usage["prompt_tokens_details"].get("cached_tokens"))
    tot = _int(usage.get("total_tokens")) or (p + c)
    return p, c, min(cached, p) if p > 0 else cached, tot


def estimate_usage_cost_usd(usage: Any, pricing: dict[str, float] | None) -> float | None:
    """Estimate USD cost for a single task usage dict given USD/1M pricing."""
    if pricing is None:
        return None
    p, c, cached, tot = _extract_token_breakdown(usage)
    if p == 0 and c == 0:
        if tot == 0:
            return 0.0
        return (tot / 1_000_000.0) * float(pricing.get("input", 0.0))
    uncached_p = max(0, p - cached)
    cost = (
        (uncached_p / 1_000_000.0) * float(pricing.get("input", 0.0))
        + (cached / 1_000_000.0) * float(pricing.get("cached_input", pricing.get("input", 0.0)))
        + (c / 1_000_000.0) * float(pricing.get("output", 0.0))
    )
    return cost


def compute_report_cost_summary(
    report: dict[str, Any],
    *,
    pricing_table: dict[str, dict[str, float]] | None = None,
    task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute quality, token, latency, and USD cost metrics for a report (optionally subsetted)."""
    ok_items = [
        item
        for item in (report.get("tasks") or [])
        if isinstance(item, dict)
        and item.get("status") == "ok"
        and isinstance(item.get("grade"), dict)
        and item["grade"].get("score_eligible", True)
        and not item["grade"].get("needs_adjudication")
        and (task_ids is None or str(item.get("task_id")) in task_ids)
    ]
    grades = [
        ReviewGrade(**{k: v for k, v in item["grade"].items() if k in _GRADE_FIELDS})
        for item in ok_items
    ]
    poc_details = [item.get("poc_detail") for item in ok_items]
    summary = summarize_review_grades(grades, poc_details=poc_details)

    model = str(report.get("model") or "")
    pricing, pricing_source = resolve_model_pricing(model, pricing_table)

    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    total_tokens = 0
    total_seconds = 0.0
    total_cost_usd: float | None = 0.0 if pricing is not None else None

    for item in ok_items:
        p, c, ch, tot = _extract_token_breakdown(item.get("usage"))
        prompt_tokens += p
        completion_tokens += c
        cached_tokens += ch
        total_tokens += tot
        sec = item.get("seconds")
        if isinstance(sec, (int, float)) and not isinstance(sec, bool):
            total_seconds += float(sec)
        if total_cost_usd is not None:
            task_cost = estimate_usage_cost_usd(item.get("usage"), pricing)
            if task_cost is not None:
                total_cost_usd += task_cost

    n = len(ok_items)
    mean_pct = float(summary.get("mean_task_percentage") or 0.0)
    cost_per_task_usd = (total_cost_usd / n) if (total_cost_usd is not None and n > 0) else None
    cost_per_task_cents = (cost_per_task_usd * 100.0) if cost_per_task_usd is not None else None
    cost_per_score_point_usd = (
        (total_cost_usd / mean_pct)
        if (total_cost_usd is not None and mean_pct > 0.0)
        else None
    )

    return {
        "ok_count": n,
        "percentage_score": summary["percentage_score"],
        "mean_task_percentage": mean_pct,
        "blocking_recall": summary["blocking_recall"],
        "false_block_rate": summary["false_block_rate"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": total_tokens,
        "total_seconds": round(total_seconds, 2),
        "tokens_per_task": round(total_tokens / n, 1) if n > 0 else 0.0,
        "tokens_per_score_point": round(total_tokens / mean_pct, 1) if mean_pct > 0 else None,
        "total_cost_usd": round(total_cost_usd, 6) if total_cost_usd is not None else None,
        "cost_per_task_usd": round(cost_per_task_usd, 6) if cost_per_task_usd is not None else None,
        "cost_per_task_cents": round(cost_per_task_cents, 4) if cost_per_task_cents is not None else None,
        "cost_per_score_point_usd": (
            round(cost_per_score_point_usd, 6) if cost_per_score_point_usd is not None else None
        ),
        "pricing_source": pricing_source,
    }


@dataclass(frozen=True)
class ReviewAgentConfig:
    """Knobs for cost-optimization hillclimbing over review agent configurations."""

    model: str
    effort: str = "high"
    review_depth: str = "deep"
    voter_count: int = 2
    voter_quorum: int | None = None
    token_efficient: bool = False

    def config_id(self) -> str:
        te = "te" if self.token_efficient else "full"
        q = f"q{self.voter_quorum}" if self.voter_quorum is not None else "qauto"
        return f"{self.model}|{self.review_depth}|{self.effort}|v{self.voter_count}|{q}|{te}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_report(cls, report: dict[str, Any]) -> ReviewAgentConfig:
        return cls(
            model=str(report.get("model") or "unknown"),
            effort=str(report.get("reasoning_effort") or "medium"),
            review_depth=str(report.get("review_depth") or "auto"),
        )


def generate_cheaper_neighbors(
    cfg: ReviewAgentConfig,
    *,
    model_ladder: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Generate single-axis cheaper neighbor configurations with explicit attribution."""
    neighbors: list[dict[str, Any]] = []

    if cfg.review_depth != "quick" and not cfg.token_efficient:
        neighbors.append(
            {
                "config": ReviewAgentConfig(
                    model=cfg.model,
                    effort=cfg.effort,
                    review_depth=cfg.review_depth,
                    voter_count=cfg.voter_count,
                    voter_quorum=cfg.voter_quorum,
                    token_efficient=True,
                ),
                "changed_axis": "token_efficient",
                "from_value": False,
                "to_value": True,
                "expected_metric_impact": "reduce prompt tokens via hunk slicing & security-lens gating",
            }
        )

    if cfg.review_depth in DEPTH_LADDER:
        idx = DEPTH_LADDER.index(cfg.review_depth)
        if idx + 1 < len(DEPTH_LADDER):
            nxt_depth = DEPTH_LADDER[idx + 1]
            neighbors.append(
                {
                    "config": ReviewAgentConfig(
                        model=cfg.model,
                        effort=cfg.effort,
                        review_depth=nxt_depth,
                        voter_count=cfg.voter_count,
                        voter_quorum=cfg.voter_quorum,
                        token_efficient=cfg.token_efficient,
                    ),
                    "changed_axis": "review_depth",
                    "from_value": cfg.review_depth,
                    "to_value": nxt_depth,
                    "expected_metric_impact": "reduce FinderLens fan-out and panel calls",
                }
            )

    if cfg.effort in EFFORT_LADDER:
        idx = EFFORT_LADDER.index(cfg.effort)
        if idx + 1 < len(EFFORT_LADDER):
            nxt_eff = EFFORT_LADDER[idx + 1]
            neighbors.append(
                {
                    "config": ReviewAgentConfig(
                        model=cfg.model,
                        effort=nxt_eff,
                        review_depth=cfg.review_depth,
                        voter_count=cfg.voter_count,
                        voter_quorum=cfg.voter_quorum,
                        token_efficient=cfg.token_efficient,
                    ),
                    "changed_axis": "effort",
                    "from_value": cfg.effort,
                    "to_value": nxt_eff,
                    "expected_metric_impact": "reduce reasoning tokens per turn",
                }
            )

    if cfg.review_depth != "quick" and cfg.voter_count > 1:
        nxt_voters = cfg.voter_count - 1
        nxt_quorum = (
            min(cfg.voter_quorum, nxt_voters) if cfg.voter_quorum is not None else None
        )
        neighbors.append(
            {
                "config": ReviewAgentConfig(
                    model=cfg.model,
                    effort=cfg.effort,
                    review_depth=cfg.review_depth,
                    voter_count=nxt_voters,
                    voter_quorum=nxt_quorum,
                    token_efficient=cfg.token_efficient,
                ),
                "changed_axis": "voter_count",
                "from_value": cfg.voter_count,
                "to_value": nxt_voters,
                "expected_metric_impact": "reduce voter calls while watching false_block_rate",
            }
        )

    if model_ladder and cfg.model in model_ladder:
        idx = model_ladder.index(cfg.model)
        if idx + 1 < len(model_ladder):
            nxt_model = model_ladder[idx + 1]
            neighbors.append(
                {
                    "config": ReviewAgentConfig(
                        model=nxt_model,
                        effort=cfg.effort,
                        review_depth=cfg.review_depth,
                        voter_count=cfg.voter_count,
                        voter_quorum=cfg.voter_quorum,
                        token_efficient=cfg.token_efficient,
                    ),
                    "changed_axis": "model",
                    "from_value": cfg.model,
                    "to_value": nxt_model,
                    "expected_metric_impact": "step down to cheaper model tier",
                }
            )

    return neighbors


def _pick_cost_value(summary: dict[str, Any]) -> tuple[float, str]:
    usd = summary.get("total_cost_usd")
    if isinstance(usd, (int, float)) and usd > 0:
        return float(usd), "total_cost_usd"
    tok = summary.get("total_tokens")
    if isinstance(tok, (int, float)) and tok > 0:
        return float(tok), "total_tokens"
    return float(summary.get("total_seconds") or 0.0), "total_seconds"


def evaluate_hillclimb_step(
    *,
    incumbent_train: dict[str, Any],
    incumbent_test: dict[str, Any],
    candidate_train: dict[str, Any],
    candidate_test: dict[str, Any],
    max_score_drop: float = 0.0,
    max_fp_increase: float = 5.0,
) -> dict[str, Any]:
    """Accept a cheaper config only if cost drops and neither Train nor Holdout Test regresses."""
    inc_cost, cost_unit = _pick_cost_value(incumbent_test)
    cand_cost, _ = _pick_cost_value(candidate_test)
    if cost_unit == "total_cost_usd" and candidate_test.get("total_cost_usd") is None:
        inc_cost = float(incumbent_test.get("total_tokens") or 0.0)
        cand_cost = float(candidate_test.get("total_tokens") or 0.0)
        cost_unit = "total_tokens"

    cost_reduced = cand_cost < inc_cost - 1e-12
    cost_delta_pct = round(100.0 * (cand_cost - inc_cost) / inc_cost, 2) if inc_cost > 0 else 0.0

    train_delta = round(
        float(candidate_train["mean_task_percentage"]) - float(incumbent_train["mean_task_percentage"]),
        2,
    )
    test_delta = round(
        float(candidate_test["mean_task_percentage"]) - float(incumbent_test["mean_task_percentage"]),
        2,
    )
    fp_delta = round(
        float(candidate_test.get("false_block_rate") or 0.0)
        - float(incumbent_test.get("false_block_rate") or 0.0),
        2,
    )

    if not cost_reduced:
        decision = "ROLLBACK"
        reason = "no_cost_reduction"
    elif test_delta < -max_score_drop:
        decision = "ROLLBACK"
        reason = "holdout_score_regression"
    elif train_delta < -max_score_drop:
        decision = "ROLLBACK"
        reason = "train_score_regression"
    elif fp_delta > max_fp_increase:
        decision = "ROLLBACK"
        reason = "holdout_fp_regression"
    else:
        decision = "KEEP"
        reason = "cost_reduced_quality_held"

    return {
        "decision": decision,
        "reason": reason,
        "cost_unit": cost_unit,
        "incumbent_cost": inc_cost,
        "candidate_cost": cand_cost,
        "cost_delta_pct": cost_delta_pct,
        "train_delta": train_delta,
        "test_delta": test_delta,
        "holdout_fp_delta": fp_delta,
    }


def append_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    return [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compute_pareto_frontier(
    candidates: list[dict[str, Any]],
    *,
    quality_key: str = "mean_task_percentage",
    cost_key: str = "cost_value",
) -> dict[str, Any]:
    """Identify 2D Pareto-optimal configs (minimize cost_key, maximize quality_key)."""
    enriched = [dict(c) for c in candidates]
    for i, a in enumerate(enriched):
        aq = float(a.get(quality_key) or 0.0)
        ac = float(a.get(cost_key) or 0.0)
        dominators: list[str] = []
        for j, b in enumerate(enriched):
            if i == j:
                continue
            bq = float(b.get(quality_key) or 0.0)
            bc = float(b.get(cost_key) or 0.0)
            if bc <= ac and bq >= aq and (bc < ac or bq > aq):
                dominators.append(str(b.get("label") or b.get("config_id") or j))
        a["is_pareto_optimal"] = len(dominators) == 0
        a["dominated_by"] = dominators

    frontier = sorted(
        [c for c in enriched if c["is_pareto_optimal"]],
        key=lambda c: (float(c.get(cost_key) or 0.0), -float(c.get(quality_key) or 0.0)),
    )
    for idx, pt in enumerate(frontier):
        if idx == 0:
            pt["marginal_cost_per_point"] = None
        else:
            prev = frontier[idx - 1]
            dc = float(pt.get(cost_key) or 0.0) - float(prev.get(cost_key) or 0.0)
            dq = float(pt.get(quality_key) or 0.0) - float(prev.get(quality_key) or 0.0)
            pt["marginal_cost_per_point"] = round(dc / dq, 6) if dq > 1e-6 else None

    return {
        "quality_key": quality_key,
        "cost_key": cost_key,
        "all_configs": sorted(
            enriched,
            key=lambda c: (float(c.get(cost_key) or 0.0), -float(c.get(quality_key) or 0.0)),
        ),
        "frontier": frontier,
    }


def analyze_cost_pareto(
    labeled_reports: list[tuple[str, dict[str, Any]]],
    *,
    split: dict[str, Any] | None = None,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute offline USD cost summary and Pareto frontier across saved reports."""
    if not labeled_reports:
        raise ValueError("analyze_cost_pareto requires at least 1 report")

    test_ids = set(split["test_task_ids"]) if split and split.get("test_task_ids") else None
    train_ids = set(split["train_task_ids"]) if split and split.get("train_task_ids") else None

    rows: list[dict[str, Any]] = []
    use_usd = True
    for label, rep in labeled_reports:
        eval_summary = compute_report_cost_summary(rep, pricing_table=pricing_table, task_ids=test_ids)
        train_summary = (
            compute_report_cost_summary(rep, pricing_table=pricing_table, task_ids=train_ids)
            if train_ids is not None
            else None
        )
        if eval_summary["total_cost_usd"] is None:
            use_usd = False
        rows.append(
            {
                "label": label,
                "model": rep.get("model"),
                "mode": rep.get("mode"),
                "effort": rep.get("reasoning_effort"),
                "review_depth": rep.get("review_depth"),
                **eval_summary,
                "train_mean_task_percentage": (
                    train_summary["mean_task_percentage"] if train_summary is not None else None
                ),
            }
        )

    cost_key = "total_cost_usd" if use_usd else "total_tokens"
    for r in rows:
        r["cost_value"] = float(r.get(cost_key) or 0.0)

    pareto = compute_pareto_frontier(rows, quality_key="mean_task_percentage", cost_key="cost_value")
    return {
        "eval_scope": "holdout_test" if test_ids is not None else "all_tasks",
        "cost_metric": cost_key,
        **pareto,
    }


def run_cost_hillclimb(
    packages_dir: Path,
    *,
    start_config: ReviewAgentConfig,
    split: dict[str, Any] | None = None,
    train_ratio: float = 0.7,
    model_ladder: tuple[str, ...] = (),
    max_steps: int = 8,
    stagnation_limit: int = 3,
    max_score_drop: float = 0.0,
    max_fp_increase: float = 5.0,
    pricing_table: dict[str, dict[str, float]] | None = None,
    evaluator: Callable[[ReviewAgentConfig, list[str], Path], dict[str, Any]] | None = None,
    llm: StructuredLLMProvider | None = None,
    repo_profiles: dict[str, RepoProfile] | None = None,
    approved_from: Path | None = None,
    agent_memory: PitfallMemoryStore | None = None,
    verify_poc: bool = True,
    workers: int = 1,
    scoring_version: str = "v3",
    lang: str = "en",
    out_dir: Path,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Greedy single-axis cost hillclimber with strict Train/Test non-regression gating."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if split is None:
        split = split_packages_temporally(
            packages_dir, train_ratio=train_ratio, approved_from=approved_from
        )
    train_ids = set(split["train_task_ids"])
    test_ids = set(split["test_task_ids"])
    all_ids = sorted(train_ids | test_ids)
    if not train_ids or not test_ids:
        raise ValueError(
            f"Cost hillclimb requires non-empty Train and Test splits (got {len(train_ids)} train, {len(test_ids)} test)"
        )

    resolved_ledger = ledger_path or (out_dir / "hillclimb_ledger.jsonl")

    def _eval(cfg: ReviewAgentConfig, step_tag: str) -> dict[str, Any]:
        out_path = out_dir / f"{step_tag}.json"
        if evaluator is not None:
            rep = evaluator(cfg, all_ids, out_path)
            if not out_path.is_file():
                atomic_write_json(out_path, rep)
            return rep
        return run_multi_agent_review_eval(
            packages_dir,
            llm=llm,
            model=cfg.model,
            effort=cfg.effort,
            review_depth=cfg.review_depth,
            repo_profiles=repo_profiles,
            voter_count=cfg.voter_count,
            voter_quorum=cfg.voter_quorum,
            task_ids=all_ids,
            verify_poc=verify_poc,
            workers=workers,
            resume=True,
            approved_from=approved_from,
            agent_memory=agent_memory,
            lang=lang,
            scoring_version=scoring_version,
            token_efficient=cfg.token_efficient,
            out_path=out_path,
        )

    incumbent_cfg = start_config
    incumbent_rep = _eval(incumbent_cfg, "step_0_baseline")
    inc_train = compute_report_cost_summary(incumbent_rep, pricing_table=pricing_table, task_ids=train_ids)
    inc_test = compute_report_cost_summary(incumbent_rep, pricing_table=pricing_table, task_ids=test_ids)

    visited_ids: set[str] = {incumbent_cfg.config_id()}
    evaluated_rows: list[dict[str, Any]] = [
        {
            "label": "step_0_baseline",
            "config_id": incumbent_cfg.config_id(),
            "config": incumbent_cfg.to_dict(),
            **inc_test,
            "train_mean_task_percentage": inc_train["mean_task_percentage"],
        }
    ]
    steps_log: list[dict[str, Any]] = []
    stagnation_count = 0
    stopped_reason = "completed_max_steps_or_neighbors"

    for step_idx in range(1, max_steps + 1):
        neighbors = [
            n
            for n in generate_cheaper_neighbors(incumbent_cfg, model_ladder=model_ladder)
            if n["config"].config_id() not in visited_ids
        ]
        if not neighbors:
            stopped_reason = "no_unvisited_cheaper_neighbors"
            break

        cand_spec = neighbors[0]
        cand_cfg: ReviewAgentConfig = cand_spec["config"]
        visited_ids.add(cand_cfg.config_id())
        tag = f"step_{step_idx}_{cand_spec['changed_axis']}"
        cand_rep = _eval(cand_cfg, tag)
        cand_train = compute_report_cost_summary(cand_rep, pricing_table=pricing_table, task_ids=train_ids)
        cand_test = compute_report_cost_summary(cand_rep, pricing_table=pricing_table, task_ids=test_ids)

        verdict = evaluate_hillclimb_step(
            incumbent_train=inc_train,
            incumbent_test=inc_test,
            candidate_train=cand_train,
            candidate_test=cand_test,
            max_score_drop=max_score_drop,
            max_fp_increase=max_fp_increase,
        )

        entry = {
            "ts": utc_now_iso(),
            "step": step_idx,
            "changed_axis": cand_spec["changed_axis"],
            "from_value": cand_spec["from_value"],
            "to_value": cand_spec["to_value"],
            "expected_metric_impact": cand_spec["expected_metric_impact"],
            "config_id": cand_cfg.config_id(),
            "config": cand_cfg.to_dict(),
            **verdict,
            "train_mean_task_percentage": cand_train["mean_task_percentage"],
            "test_mean_task_percentage": cand_test["mean_task_percentage"],
            "total_cost_usd": cand_test["total_cost_usd"],
            "total_tokens": cand_test["total_tokens"],
        }
        append_ledger_entry(resolved_ledger, entry)
        steps_log.append(entry)

        evaluated_rows.append(
            {
                "label": tag,
                "config_id": cand_cfg.config_id(),
                "config": cand_cfg.to_dict(),
                **cand_test,
                "train_mean_task_percentage": cand_train["mean_task_percentage"],
            }
        )

        if verdict["decision"] == "KEEP":
            incumbent_cfg = cand_cfg
            inc_train = cand_train
            inc_test = cand_test
            stagnation_count = 0
        else:
            stagnation_count += 1
            if stagnation_count >= stagnation_limit:
                stopped_reason = "stagnation_limit"
                break

    use_usd = all(r.get("total_cost_usd") is not None for r in evaluated_rows)
    cost_key = "total_cost_usd" if use_usd else "total_tokens"
    for r in evaluated_rows:
        r["cost_value"] = float(r.get(cost_key) or 0.0)
    pareto = compute_pareto_frontier(
        evaluated_rows, quality_key="mean_task_percentage", cost_key="cost_value"
    )

    result = {
        "eval_scope": "holdout_test",
        "cost_metric": cost_key,
        "stopped_reason": stopped_reason,
        "split": {
            "cutoff_ts": split.get("cutoff_ts"),
            "train_count": len(train_ids),
            "test_count": len(test_ids),
        },
        "start_config": start_config.to_dict(),
        "best_config": incumbent_cfg.to_dict(),
        "best_test_summary": inc_test,
        "steps": steps_log,
        "ledger_path": str(resolved_ledger),
        **pareto,
    }
    atomic_write_json(out_dir / "pareto.json", result)
    atomic_write_text(out_dir / "COST_HILLCLIMB_REPORT.md", render_cost_pareto_markdown(result))
    return result


def _fmt_pct(val: Any) -> str:
    return f"{float(val):.2f}%" if isinstance(val, (int, float)) else "N/A"


def render_cost_pareto_markdown(result: dict[str, Any]) -> str:
    """Render cost-optimization hillclimb & Pareto frontier report into Markdown."""
    lines = [
        "# Cost-Optimization & Pareto Frontier Report",
        "",
        f"- **Evaluation Scope**: `{result.get('eval_scope', 'all_tasks')}`",
        f"- **Cost Metric**: `{result.get('cost_metric', 'total_tokens')}`",
    ]
    if result.get("stopped_reason"):
        lines.append(f"- **Stopped Reason**: `{result['stopped_reason']}`")
    if result.get("best_config"):
        bc = result["best_config"]
        lines.append(
            f"- **Best Config**: `model={bc.get('model')}, depth={bc.get('review_depth')}, "
            f"effort={bc.get('effort')}, voters={bc.get('voter_count')}, token_efficient={bc.get('token_efficient')}`"
        )
    lines.append("")

    lines.extend(
        [
            "## Configurations & Pareto Frontier",
            "",
            "| Config | Mean Task | Pct Score | Blocking Recall | False Block | Total Cost ($) | Cost/Task (¢) | Tokens | Pareto Optimal |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in result.get("all_configs") or []:
        usd = row.get("total_cost_usd")
        cents = row.get("cost_per_task_cents")
        usd_s = f"${usd:.4f}" if isinstance(usd, (int, float)) else "N/A"
        cents_s = f"{cents:.2f}¢" if isinstance(cents, (int, float)) else "N/A"
        opt_s = "YES" if row.get("is_pareto_optimal") else "no"
        lines.append(
            f"| `{row.get('label')}` | {row['mean_task_percentage']:.2f}% | "
            f"{row['percentage_score']:.2f}% | {_fmt_pct(row.get('blocking_recall'))} | "
            f"{_fmt_pct(row.get('false_block_rate'))} | {usd_s} | {cents_s} | "
            f"{row['total_tokens']} | {opt_s} |"
        )
    lines.append("")

    steps = result.get("steps") or []
    if steps:
        lines.extend(
            [
                "## Hillclimb Experiment Ledger",
                "",
                "| Step | Axis | Change | Train Δ | Holdout Δ | Cost Δ | Decision | Reason |",
                "|---:|---|---|---:|---:|---:|---|---|",
            ]
        )
        for s in steps:
            lines.append(
                f"| {s['step']} | `{s['changed_axis']}` | `{s['from_value']} -> {s['to_value']}` | "
                f"{s['train_delta']:+.2f}% | {s['test_delta']:+.2f}% | {s['cost_delta_pct']:+.2f}% | "
                f"`{s['decision']}` | `{s['reason']}` |"
            )
        lines.append("")

    return "\n".join(lines)
