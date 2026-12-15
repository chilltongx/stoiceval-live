"""Immutable, optional review guidance. Raw authoring observations never enter prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stoiceval_live.memory.pitfall_memory import REVIEW_RULE_TEXT, PitfallMemoryStore
from stoiceval_live.utils import parse_instant, sha256_json


def freeze_review_guidance(
    memory: PitfallMemoryStore | None, packages_dir: Path, tasks: list[dict[str, Any]]
) -> tuple[str | None, dict[str, list[str]]]:
    """Choose only approved fixed templates that predate the task and are outside this batch."""
    if memory is None:
        return None, {}
    snapshot = memory.load_snapshot()
    facts = snapshot.get("facts") or {}
    if snapshot.get("track") != "authoring" or (
        facts and snapshot.get("snapshot_hash") != sha256_json(facts)
    ):
        raise ValueError("Review memory needs a consistent authoring snapshot")
    cohort = {}
    for entry in tasks:
        directory = Path(entry["package_dir"])
        if not directory.is_dir():
            directory = packages_dir / directory.name
        gt = json.loads((directory / "ground_truth.json").read_text(encoding="utf-8"))
        cohort[entry["task_id"]] = (
            str(gt.get("repo") or "").lower(),
            str(gt.get("pr_number") or ""),
            str(gt.get("context_cutoff_ts") or gt.get("snapshot_ts") or ""),
        )
    prs = {(repo, pr) for repo, pr, _ in cohort.values()}
    guidance = {}
    for tid, (repo, pr, snapshot_time) in cohort.items():
        topics = set()
        if not repo or not pr or not snapshot_time:
            continue
        cutoff = parse_instant(snapshot_time)
        for fact in facts.values():
            topic = fact.get("topic")
            source_pr = str(fact.get("source_pr") or "")
            source = fact.get("source_task_id")
            if (
                fact.get("status") != "active"
                or fact.get("repo") != repo
                or not source
                or source in cohort
                or not source_pr
                or (repo, source_pr) in prs
                or topic not in REVIEW_RULE_TEXT
                or fact.get("hygiene_violations")
                or not str(fact.get("kind", "")).startswith(
                    ("review_curation", "review_arbitration", "review_probe")
                )
            ):
                continue
            try:
                times = [
                    parse_instant(str(fact.get(k) or ""))
                    for k in ("source_snapshot_ts", "recorded_at", "promoted_at")
                ]
            except ValueError:
                continue
            if times[0] <= times[1] <= times[2] < cutoff:
                topics.add(topic)
        guidance[tid] = sorted(topics)[:4]
    return sha256_json(
        {
            "policy": "review-templates-v1",
            "snapshot": sha256_json(facts),
            "rules": REVIEW_RULE_TEXT,
            "selection": guidance,
        }
    ), guidance


def guidance_text(topics: list[str]) -> str:
    if not topics:
        return ""
    return "\n\n## Historical Repository Pitfalls\n" + "\n".join(
        f"- [{topic}] {REVIEW_RULE_TEXT[topic]}" for topic in topics
    )
