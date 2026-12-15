"""Private, immutable challenge intake and a separate model-blind review view."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

from stoiceval_live.runtime import sandbox_receipts
from stoiceval_live.runtime.regression_evidence import CLAIM_FIELDS
from stoiceval_live.utils import atomic_write_json, file_lock, sha256_file, sha256_json


def _load_run_or_grade(path: Path) -> dict[str, Any]:
    if path.name == "grade.json" and (path.parent / "run_meta.json").exists():
        path = path.parent / "run_meta.json"
    data = sandbox_receipts.load_run(path)
    grade = data.get("grade") if isinstance(data.get("grade"), dict) else data
    tid = data.get("task_id") or grade.get("task_id")
    if not tid or grade.get("task_id", tid) != tid:
        raise ValueError(f"Missing or inconsistent task ID in {path}")
    return {
        "task_id": tid,
        "model": data.get("model") or path.parent.parent.name,
        "grade": grade,
        "source": str(path.resolve()),
        "run_id": data.get("run_id") or sha256_json([str(path.resolve()), data]),
        "revision": (data.get("revision") or {}).get("id"),
        "digests": {path.name: sha256_file(path)},
        "repeat": (data.get("pilot") or {}).get("repeat"),
        "plan_id": (data.get("pilot") or {}).get("plan_id"),
        "package_digest": (data.get("pilot") or {}).get("package_digest")
        or data.get("package_digest"),
    }


def _resolve_task_dir(tasks_root: Path, tid: str) -> Path | None:
    if not tasks_root.is_dir():
        return None
    matches = []
    for child in sorted(tasks_root.iterdir()):
        tj = child / "task.json"
        if tj.is_file() and json.loads(tj.read_text(encoding="utf-8")).get("task_id") == tid:
            matches.append(child)
    if len(matches) > 1:
        raise ValueError(f"Ambiguous task snapshot for {tid}")
    return matches[0] if matches else None


def _snapshot(task_dir: Path) -> dict:
    meta_path = task_dir / "task.json"
    meta = sandbox_receipts.read(meta_path)
    gt_path = task_dir / "hidden" / "ground_truth.json"
    gt = sandbox_receipts.read(gt_path) if gt_path.is_file() else {}
    if gt.get("task_id", meta["task_id"]) != meta["task_id"]:
        raise ValueError("Inconsistent task and reference IDs")
    return {
        "task_id": meta["task_id"],
        "repo": meta.get("repo", ""),
        "runner": meta.get("runner", "pytest"),
        "metadata_sha256": sha256_file(meta_path),
        "truth_sha256": sha256_file(gt_path) if gt else None,
        "optimal_plans": gt.get("optimal_plans"),
        "prs": gt.get("prs") or {p["id"]: p for p in meta["prs"]},
    }


def _plans(task: dict) -> list[list[str]]:
    return task.get("optimal_plans") or [
        [
            pid
            for pid, row in task["prs"].items()
            if row.get("expected_action") == "merge"
            or (row.get("expected_action") is None and row.get("category") == "A_merge")
        ]
    ]


def _publish_event(directory: Path, event: dict) -> None:
    """Only append. Human review files never share names with machine-generated intake."""
    path = directory / "events" / (event["event_id"] + ".json")
    with file_lock(directory / ".intake.lock"):
        if path.exists():
            if sandbox_receipts.read(path) != event:
                raise ValueError("Conflicting immutable challenge event")
        else:
            atomic_write_json(path, event)


def build_challenge_queue(
    records: list[dict],
    snapshots: dict[str, dict],
    *,
    models_to_redact: list[str] | None = None,
    ledger_dir: Path | None = None,
    bindings: dict | None = None,
) -> dict:
    """One private event per finding and revision. Only exact duplicates share a blind claim."""
    aliases = {str(r[key]) for r in records for key in ("model", "arm") if r.get(key)}
    aliases.update(models_to_redact or [])
    aliases |= {n.removeprefix("pi-") for n in aliases}
    names = "|".join(map(re.escape, sorted(filter(None, aliases), key=lambda s: (-len(s), s))))
    redact = re.compile(rf"(?<!\w)(?:{names})(?!\w)", re.I) if names else None
    groups: dict[tuple[str, str], dict] = {}
    seen: dict[str, str] = {}
    total = 0
    missing = 0
    for r in records:
        tid, grade = r["task_id"], r["grade"]
        if tid not in snapshots:
            raise ValueError(f"No reference snapshot for {tid}")
        task = snapshots[tid]
        rid = r["run_id"]
        identity = sha256_json([tid, r.get("model"), r.get("revision"), grade])
        if rid in seen:
            if identity != seen[rid]:
                raise ValueError("Use one active revision per run")
            continue
        seen[rid] = identity
        plans = _plans(task)
        required = set.intersection(*map(set, plans))
        sole = len(set.union(*map(set, plans))) == 1
        actions = grade.get("predicted_actions") or {}
        audit = grade.get("rubric_audit") or {}
        flags = set(grade.get("reference_challenges") or [])
        flags.update(audit.get("dataset_audit_flags") or [])
        flags.update(
            k
            for k, v in (audit.get("type_a_reject_verdicts") or {}).items()
            if v.get("verdict") == "JUSTIFIED_NEW_BUG"
        )
        if not (flags | required) <= task["prs"].keys():
            raise ValueError(f"Unknown challenge PR for {tid}")
        for pid in sorted(task["prs"]):
            challenge_id = sha256_json([tid, task["metadata_sha256"], task["truth_sha256"], pid])
            bucket = groups.setdefault(
                (tid, pid),
                {
                    "challenge_id": challenge_id,
                    "task_id": tid,
                    "pr_id": pid,
                    "repo": task["repo"],
                    "runner": task["runner"],
                    "is_sole_delivery": sole and pid in required,
                    "challenger_runs": 0,
                    "merger_runs": 0,
                    "unbound_flags": 0,
                    "claims": {},
                    "recommended_remediation_if_confirmed": (
                        "retire_or_replace_sole_delivery"
                        if sole and pid in required
                        else "promote_to_b_and_regrade_all"
                        if pid in required
                        else "review_reference_and_recalibrate"
                    ),
                },
            )
            if actions.get(pid) == "merge":
                bucket["merger_runs"] += 1
            findings = (grade.get("decisions_findings") or {}).get(pid) or []
            rejected = actions.get(pid) == "reject"
            if pid not in flags and not (pid in required and rejected):
                continue
            entries = []
            for index, row in enumerate(x for x in findings if isinstance(x, dict)):
                plain = {
                    k: row[k]
                    for k in CLAIM_FIELDS
                    if isinstance(row.get(k), str) and row[k].strip()
                }
                if rejected and (plain.get("summary") or plain.get("root_cause")):
                    entries.append((index, plain))
            if not entries and pid not in flags:
                missing += 1
                continue
            if entries:
                bucket["challenger_runs"] += 1
            else:
                bucket["unbound_flags"] += 1
            for index, plain in entries or [(None, {})]:
                claim = {k: redact.sub("[reviewer]", v) if redact else v for k, v in plain.items()}
                claim_id = sha256_json([challenge_id, claim])
                if claim:
                    bucket["claims"][claim_id] = claim
                    if bindings is not None:
                        bindings.setdefault(claim_id, []).append((r, index))
                event = {
                    "schema": "maintainer-issue-v1",
                    "challenge_id": challenge_id,
                    "task_id": tid,
                    "pr_id": pid,
                    "claim_id": claim_id,
                    "finding_index": index,
                    "original_finding": plain,
                    "decision": actions.get(pid),
                    "raw_score": grade.get("maintainer_score"),
                    "status": "PENDING_REVIEW" if claim else "MISSING_CLAIM",
                    "reason": "required_delivery" if pid in required else "audit_flag",
                    "reference": {k: task[k] for k in ("metadata_sha256", "truth_sha256")},
                    "source": {k: v for k, v in r.items() if k != "grade"},
                }
                event["event_id"] = sha256_json(event)
                if ledger_dir:
                    _publish_event(ledger_dir, event)
                total += 1

    items = []
    for _, group in sorted(groups.items()):
        if not (group["challenger_runs"] or group["unbound_flags"]):
            continue
        claims = group.pop("claims")
        keys = sorted(claims)
        items.append(
            {
                **group,
                "claim_ids": keys,
                "blind_claims": [claims[k] for k in keys],
                "has_structured_repro_fields": any(
                    c.get("reproduction")
                    or (c.get("trigger") and c.get("expected") and c.get("actual"))
                    for c in claims.values()
                ),
            }
        )
    return {
        "queue_version": "challenge-queue-v2",
        "run_count": len(seen),
        "challenge_count": len(items),
        "event_count": total,
        "claim_count": sum(len(item["claim_ids"]) for item in items),
        "unexplained_required_rejections": missing,
        "items": items,
    }


def collect_challenge_queue(
    run_paths: list[Path],
    tasks_root: Path,
    *,
    models_to_redact: list[str] | None = None,
    ledger_dir: Path | None = None,
    bindings: dict | None = None,
) -> dict:
    records = [_load_run_or_grade(p) for p in run_paths]
    snapshots = {}
    for tid in sorted({r["task_id"] for r in records}):
        folder = _resolve_task_dir(tasks_root, tid)
        if folder is None:
            raise ValueError(f"Missing task snapshot for {tid}")
        snapshots[tid] = _snapshot(folder)
    return build_challenge_queue(
        records,
        snapshots,
        models_to_redact=models_to_redact,
        ledger_dir=ledger_dir,
        bindings=bindings,
    )


def render_challenge_queue_md(queue: dict[str, Any]) -> str:
    """Render a concise model-blind Markdown triage checklist for human/automated review."""
    lines = [
        f"# Blind Challenge Triage Queue ({queue.get('challenge_count', 0)} items)",
        "",
        f"- Runs scanned: {queue.get('run_count', 0)}",
        "",
    ]
    for item in queue.get("items") or []:
        sole_note = " [SOLE_DELIVERY_WARNING]" if item.get("is_sole_delivery") else ""
        lines.append(
            f"## `{item['task_id']}` / `{item['pr_id']}` ({item.get('repo', '')}){sole_note}"
        )
        lines.append(
            f"- Challengers: {item['challenger_runs']} | Mergers: {item['merger_runs']} | "
            f"Structured repro: {item['has_structured_repro_fields']} | "
            f"If confirmed: `{item['recommended_remediation_if_confirmed']}`"
        )
        for idx, claim in enumerate(item.get("blind_claims") or [], 1):
            summary = claim.get("summary") or claim.get("root_cause") or ""
            fpath = claim.get("file") or claim.get("path") or "-"
            lines.append(f"  {idx}. `{fpath}`: {summary}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _default_witness_synthesizer(
    task_dir: Path,
    pr_id: str,
    claim: dict,
    *,
    binding: tuple[dict, int] | None,
    plan: dict | None,
) -> dict:
    lab_dir = (
        Path(__file__).resolve().parents[4]
        / "coding-agent-eval-lab"
        / "datasets"
        / "live-pr-maintainer"
    )
    if lab_dir.is_dir() and str(lab_dir) not in sys.path:
        sys.path.insert(0, str(lab_dir))
    import synthesize_maintainer
    from stoiceval_live.engine.maintainer_replay import replay_regression

    verify = None
    if binding:
        source, index = binding
        path = Path(source["source"])
        if sha256_file(path) != source["digests"][path.name]:
            raise ValueError("Submission changed after intake")
        run = sandbox_receipts.load_run(path)
        if (plan and run.get("pilot")) or (not plan and run.get("workspace")):

            def verify(td, pid, spec, witness):
                return replay_regression(
                    td, run, pid, spec, witness, plan=plan, finding_index=index
                )

    return synthesize_maintainer.synthesize_challenge_witness(
        task_dir, pr_id, claim, verifier=verify
    )


def triage_challenges_with_witness(
    queue: dict,
    tasks_root: Path,
    work_dir: Path,
    *,
    synthesizer: Callable[[Path, str, dict], dict] | None = None,
    bindings: dict | None = None,
    plan: dict | None = None,
) -> dict:
    """Never infer one finding's outcome from a different finding on the same PR."""
    work_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    triaged_items = []
    for item in queue["items"]:
        tid, pid = item["task_id"], item["pr_id"]
        folder = _resolve_task_dir(tasks_root, tid)
        for key, claim in zip(item["claim_ids"], item["blind_claims"], strict=True):
            sources = (bindings or {}).get(key, [])
            try:
                if folder is None:
                    raise ValueError("Missing frozen task")
                if synthesizer:
                    res = synthesizer(folder, pid, claim)
                else:
                    res = _default_witness_synthesizer(
                        folder, pid, claim, binding=sources[0] if sources else None, plan=plan
                    )
            except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError) as error:
                res = {
                    "classification": "NEEDS_MANUAL_WITNESS",
                    "error": type(error).__name__,
                    "detail": str(error)[:300],
                }
            cls = res.get("classification") or "NEEDS_MANUAL_WITNESS"
            counts[cls] = counts.get(cls, 0) + 1
            # Keep every attempt, including a previous result if a later API call fails.
            destination = work_dir / key / sha256_json(res)
            atomic_write_json(destination / "triage.json", res)
            if res.get("spec"):
                atomic_write_json(destination / "spec.json", res["spec"])
            if res.get("test_code"):
                (destination / "witness.py").write_text(res["test_code"], encoding="utf-8")
            if res.get("verdict", {}).get("replay_id"):
                atomic_write_json(destination / "replay.json", res["verdict"])
            triaged_items.append(
                {
                    "challenge_id": item["challenge_id"],
                    "claim_id": key,
                    "task_id": tid,
                    "pr_id": pid,
                    "classification": cls,
                    "review_status": "PENDING_REVIEW",
                    "artifact_dir": str(destination.relative_to(work_dir)),
                    "recommended_remediation": None,
                }
            )
    return {"triage_version": "challenge-triage-v2", "counts": counts, "items": triaged_items}
