"""Pre-freeze latent-defect probe for `merge_ready` review tasks.

Maintainer approval does not prove a patch is clean. This gate runs a strong blind reviewer that is
told to report a defect only when it can supply an executable PoC (fails on base+PR, passes on
base). Tasks whose PoC verifies are quarantined for human adjudication instead of being frozen as
clean negatives.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
from typing import Any, Callable

from stoiceval_live.engine.review_pipeline import (
    build_blind_review_prompt,
    codex_blind_review,
)
from stoiceval_live.engine.review_release import package_digest
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.runtime.review_grader import classify_poc_outcome, ReviewVerdict
from stoiceval_live.utils import atomic_write_json

PROBE_PROMPT_SUFFIX = (
    "\n\nBug-hunt mode: this PR was approved by maintainers, but approval is not proof. "
    "Report a defect ONLY if you can supply a standalone `poc_file` or a strict `poc_patch` + `poc_test_cmd` where the test PASSES on `repo/` alone "
    "and FAILS once `pr.patch` is applied, with an assertion failure (not an import/collection error). "
    "Otherwise return `merge_ready` with empty `issues`, null `poc_file`, empty `poc_patch` and empty `poc_test_cmd`."
)


def _resolve_dir(raw: str, packages_dir: Path) -> Path:
    cand = Path(raw)
    if cand.is_dir():
        return cand
    by_name = packages_dir / cand.name
    return by_name if by_name.is_dir() else cand


def probe_latent_defects(
    packages_dir: Path,
    *,
    model: str,
    api_base: str,
    api_key_env: str = "STOICEVAL_API_KEY",
    approved_from: Path | None = None,
    labels: tuple[str, ...] = ("merge_ready",),
    effort: str = "high",
    timeout_sec: int = 600,
    workers: int = 2,
    memory_dir: Path | None = None,
    out_path: Path | None = None,
    runner: Callable[..., dict[str, Any]] = codex_blind_review,
) -> dict[str, Any]:
    """Probe packaged tasks of the given labels; quarantine those with a verified PoC."""
    manifest = json.loads((packages_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = [t for t in (manifest.get("tasks") or []) if t.get("status") == "ok"]
    if approved_from is not None:
        approved = set(json.loads(approved_from.read_text(encoding="utf-8")).get("approved_task_ids") or [])
        entries = [t for t in entries if t["task_id"] in approved]
    memory = PitfallMemoryStore(memory_dir) if memory_dir else None
    mem_lock = threading.Lock()
    prompt = build_blind_review_prompt() + PROBE_PROMPT_SUFFIX

    def _run_one(entry: dict[str, Any]) -> dict[str, Any]:
        tid = str(entry["task_id"])
        label = str(entry.get("label") or "")
        if label not in labels:
            return {"task_id": tid, "label": label, "status": "skipped_label"}
        pkg_dir = _resolve_dir(str(entry["package_dir"]), packages_dir)
        gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))
        res = runner(
            pkg_dir,
            gt,
            model=model,
            api_base=api_base,
            api_key_env=api_key_env,
            effort=effort,
            timeout_sec=timeout_sec,
            prompt=prompt,
            verify_poc=True,
        )
        if res.get("status") != "ok":
            return {"task_id": tid, "label": label, "status": "error", "error": str(res.get("error"))}
        verdict = ReviewVerdict.from_dict(res["verdict"])
        outcome = classify_poc_outcome(res.get("poc_detail"))
        if outcome == "verified" or res.get("poc_verified"):
            status = "quarantined"
        elif outcome in {"env_error", "timeout", "patch_apply_failed", "pr_invalid_failure", "control_error"}:
            status = "error"
        elif (verdict.decision != "merge_ready" or verdict.issues or verdict.poc_patch.strip()
              or verdict.poc_test_cmd.strip() or outcome != "no_poc"):
            status = "needs_review"
        else:
            status = "clean_after_probe"
        row: dict[str, Any] = {
            "task_id": tid,
            "label": label,
            "status": status,
            "package_digest": package_digest(pkg_dir),
            "decision": verdict.decision,
            "poc_outcome": outcome,
            "verdict": res["verdict"],
            "poc_detail": res.get("poc_detail"),
        }
        if status == "quarantined" and memory is not None:
            summary = "; ".join(i.summary for i in verdict.issues if i.summary)[:300] or "verified PoC"
            with mem_lock:
                fact = memory.record_lesson(
                    repo=str(gt.get("repo") or ""),
                    source_task_id=str(gt.get("task_id") or tid),
                    source_pr=gt.get("pr_number"),
                    paths=list(gt.get("changed_files") or []),
                    findings=[f"Approved patch has a verified defect: {summary}"],
                    improvements=[],
                    kind="review_probe_quarantine",
                    topic="approval-missed-defect",
                )
            row["distilled_fact_id"] = fact["id"] if fact else None
        return row

    def _checked(entry: dict[str, Any]) -> dict[str, Any]:
        try:
            return _run_one(entry)
        except Exception as exc:
            return {"task_id": entry["task_id"], "label": entry.get("label"), "status": "error", "error": str(exc)}

    results: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(entries) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_checked, e): e["task_id"] for e in entries}
            for fut in as_completed(futs):
                row = fut.result()
                results[row["task_id"]] = row
    else:
        for e in entries:
            row = _checked(e)
            results[row["task_id"]] = row

    ordered = [results[e["task_id"]] for e in entries]
    quarantined = [r for r in ordered if r["status"] == "quarantined"]
    counts = {
        "total": len(ordered),
        "probed": sum(1 for r in ordered if r["status"] != "skipped_label"),
        "needs_review": sum(1 for r in ordered if r["status"] == "needs_review"),
        "quarantined": len(quarantined),
        "clean_after_probe": sum(1 for r in ordered if r["status"] == "clean_after_probe"),
        "error": sum(1 for r in ordered if r["status"] == "error"),
        "skipped_label": sum(1 for r in ordered if r["status"] == "skipped_label"),
    }
    report = {
        "model": model,
        "effort": effort,
        "labels": list(labels),
        "counts": counts,
        "approved_task_ids": [
            row["task_id"] for row in ordered
            if row["status"] == "clean_after_probe"
            or (row["status"] == "skipped_label" and row["label"] != "merge_ready")
        ],
        "quarantined": [
            {"task_id": r["task_id"], "verdict": r["verdict"], "poc_detail": r["poc_detail"]}
            for r in quarantined
        ],
        "tasks": ordered,
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report
