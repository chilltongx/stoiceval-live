"""Pre-register a small temporal holdout and summarize matched blind runs."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path, PureWindowsPath
from statistics import mean, pstdev
from typing import Any

from stoiceval_live.runtime import sandbox_receipts
from stoiceval_live.runtime.behavior import BehaviorLibrary
from stoiceval_live.runtime.maintainer_layout import (
    LAYOUT_VERSION,
    audit_positions,
    display_order,
    layout_digest,
    package_digest,
    position_controls,
    preservation_gaps,
)
from stoiceval_live.runtime.regression_evidence import (
    INCONCLUSIVE,
    blind_case,
    validate_replay,
)
from stoiceval_live.utils import parse_instant, sha256_json


def _checked_layout(
    folder: Path, data: dict[str, Any], receipt: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    gt = json.loads((folder / "hidden/ground_truth.json").read_text(encoding="utf-8"))
    ids = [pr["id"] for pr in data["prs"]]
    plans = gt["optimal_plans"]
    presentation = display_order(ids, receipt["fingerprint"])
    if (
        gt["task_id"] != data["task_id"]
        or gt["repo"] != data["repo"]
        or set(ids) != set(gt["prs"])
        or gt["review_policy"] != "release-evidence-v2"
        or receipt["review_policy"] != gt["review_policy"]
        or receipt["layout_version"] != LAYOUT_VERSION
        or layout_digest(presentation) != receipt["order_digest"]
        or package_digest(folder) != receipt["package_digest"]
        or preservation_gaps(folder, gt)
        or gt.get("evidence_gaps")
        or not plans
        or not all(plans)
        or not set.union(*map(set, plans)) <= set(gt["a_feature_map"])
    ):
        raise ValueError("Unbound package, presentation or evidence")
    expected = {
        "repeat",
        "wrong_decisions",
        "merge_all",
        "reject_all",
        "blind_order",
        "rotated_order",
    }
    expected.update(f"oracle_{index}" for index in range(len(plans)))
    expected.update(f"preservation_{pid}" for pid in gt["a_feature_map"])
    if gt.get("b_trap_map"):
        expected.add("one_poison")
    expected.update(f"interaction_{index}" for index in range(len(gt.get("interactions", []))))
    if plans and len(plans[0]) < len(ids):
        expected.update(("no_findings", "file_only"))
    checks = receipt["checks"]
    if not expected <= checks.keys() or any(
        row.get("passed") is not True for row in checks.values()
    ):
        raise ValueError("Incomplete meta-evaluation")
    return position_controls(presentation, plans)


def archived_layout_audit(directories: list[Path]) -> dict[str, Any]:
    """Analyze stored order only. This diagnostic neither executes code nor admits tasks."""
    layouts = []
    seen = set()
    for folder in directories:
        data = json.loads((folder / "task.json").read_text(encoding="utf-8"))
        truth = json.loads((folder / "hidden/ground_truth.json").read_text(encoding="utf-8"))
        if data["task_id"] in seen or truth["task_id"] != data["task_id"]:
            raise ValueError("Mismatched or duplicate task")
        seen.add(data["task_id"])
        ids = sorted(pr["id"] for pr in data["prs"])
        if set(ids) != set(truth["prs"]) or len(ids) != len(set(ids)):
            raise ValueError("Mismatched or duplicate PR identifiers")
        plans = truth.get("optimal_plans") or [
            [pid for pid, pr in truth["prs"].items() if pr["expected_action"] == "merge"]
        ]
        layouts.append(position_controls(ids, plans))
    return {"status": "DIAGNOSTIC_ONLY", "basis": "archived_order", **audit_positions(layouts)}


def _authoring_digest(directory: Path, digest: str, truth: dict) -> str:
    """A clean model opinion is only one prerequisite for the mechanical pilot gates."""
    audit = sandbox_receipts.read(directory / "authoring-audit.json")
    owners = set(truth["a_feature_map"])
    mandatory = set(truth["p2p_tests"] + truth.get("guard_tests", []) + truth.get("b_trap_tests", []))
    singles = {
        row["merged"][0] for row in truth.get("matrix", [])
        if len(row["merged"]) == 1 and row["merged"][0] in owners
        and not set(row["failed"]) & (mandatory | set(truth["a_feature_map"][row["merged"][0]]))
    }
    if len(singles) < 2:
        raise ValueError("Need two independently deliverable changes")
    results = audit["results"]
    if (
        audit.get("audit_policy") != "independent-public-contract-v1"
        or audit.get("task_id") != truth["task_id"]
        or audit.get("package_digest") != digest
        or len(results) != len(owners) or {r["pr_id"] for r in results} != owners
    ):
        raise ValueError("Incomplete authoring audit")
    for result in results:
        roles = {
            entry["role"] for entry in result["audit_passes"]
            if entry.get("model") == "gpt-6.3-astra" and entry.get("effort") == "medium"
            and any(q["request"]["action"] == "read" and set(q["paths"]) - {"PR.diff"}
                    for q in entry["lookups"])
        }
        if (roles != {"functional_regression", "contract"} or not result.get("audit_complete")
            or result.get("status") != "clean_no_regression"):
            raise ValueError("Missing independent authoring evidence")
    return sha256_json(audit)


def pilot_plan(
    directories: list[Path], since: str, models: list[str], repeats: int = 2, limit: int = 30
) -> dict[str, Any]:
    cutoff = parse_instant(since)
    if (
        not all(model.strip() for model in models)
        or len(models) < 2
        or len({model.strip().casefold() for model in models}) != len(models)
        or repeats < 2
        or not 1 <= limit <= 30
    ):
        raise ValueError("Pilot requires distinct models, >=2 repetitions and 1..30 tasks")
    tasks = {}
    excluded = []
    used = set()
    layouts = []
    for directory in sorted(directories):
        data = json.loads((directory / "task.json").read_text(encoding="utf-8"))
        tid = data["task_id"]
        path = directory / "meta-eval.json"
        meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        reasons = []
        if data.get("remediation_history"):
            reasons.append("previously_exposed_task")
        if (
            not meta.get("passed")
            or not meta.get("eligible_for_pilot")
            or not meta.get("fingerprint")
            or meta.get("task_id") != tid
            or meta.get("evidence_gaps")
        ):
            reasons.append("missing_or_failed_meta_evaluation")
        prs = data.get("prs", [])
        upstream = {(data["repo"].casefold(), str(pr.get("upstream_pr") or "")) for pr in prs}
        if not prs or len(upstream) != len(prs) or any(not number for _, number in upstream):
            reasons.append("missing_or_duplicate_provenance")
        if used & upstream or tid in tasks:
            reasons.append("overlaps_selected_task")
        try:
            if any(parse_instant(pr["snapshot_ts"]) <= cutoff for pr in prs):
                reasons.append("outside_time_holdout")
        except (KeyError, AttributeError, ValueError):
            reasons.append("unknown_snapshot_time")
        if len(tasks) >= limit:
            reasons.append("pilot_capacity")
        if not reasons:
            try:
                layout = _checked_layout(directory, data, meta)
            except (OSError, KeyError, TypeError, ValueError):
                reasons.append("missing_or_stale_controls")
        if reasons:
            excluded.append({"task_id": tid, "reasons": reasons})
            continue
        truth = json.loads((directory / "hidden/ground_truth.json").read_text(encoding="utf-8"))
        try:
            authoring = _authoring_digest(directory, meta["package_digest"], truth)
        except (OSError, KeyError, TypeError, ValueError):
            excluded.append({"task_id": tid, "reasons": ["missing_independent_audit_or_delivery"]})
            continue
        layouts.append(layout)
        tasks[tid] = {
            "authoring_audit_digest": authoring,
            "repo": data["repo"],
            "package_digest": meta["package_digest"],
            "optimal_plans": truth["optimal_plans"],
            "fingerprint": meta["fingerprint"],
            "order_digest": meta["order_digest"],
            "receipt_digest": sha256_json(meta),
            "pr_ids": sorted(pr["id"] for pr in prs),
            "evidence_paths": {
                pid: info.get("source_paths") or info.get("defective_files") or []
                for pid, info in truth["prs"].items() if isinstance(info, dict)
            },
            "release_mode": data.get("release_mode", "independent"),
            "source_prs": sorted(number for _, number in upstream),
        }
        used.update(upstream)
    audit = audit_positions(layouts)
    if audit["alerts"]:
        excluded.extend({"task_id": tid, "reasons": ["cohort_position_bias"]} for tid in tasks)
        tasks.clear()
    plan = {
        "sandbox_protocol": sandbox_receipts.PROTOCOL,
        "layout_version": LAYOUT_VERSION,
        "position_audit": audit,
        "since": since,
        "models": models,
        "repeats": repeats,
        "tasks": tasks,
        "excluded": excluded,
    }
    return {**plan, "plan_id": sha256_json(plan)}


def _resolve_claim(
    votes: list[dict[str, Any]],
    replay: dict[str, Any] | None,
    *,
    contradicts: bool,
    deliverable: bool,
    specific: bool,
) -> str:
    """A vote can request a challenge. Only a paired test plus review can uphold one."""
    decisions = {item["verdict"] for item in votes}
    if "NEW_DEFECT" in decisions and (not replay or len(decisions) > 1):
        return "dataset_review"
    if len(decisions) > 1 or "UNCERTAIN" in decisions:
        return "adjudication"
    if len(votes) < 2:
        return "pending_reviews"
    if not replay:
        if decisions == {"UNSUPPORTED"}:
            return "needs_replay" if contradicts and specific else "unsupported"
        return "needs_replay" if contradicts else "supported"

    if any(item.get("replay_id") != replay["replay_id"] for item in votes):
        return "pending_replay_review"
    if replay["outcome"]["classification"] in INCONCLUSIVE:
        return "inconclusive_replay"
    reasons = {item.get("contract_verdict") for item in votes}
    reference_failed = bool(replay["outcome"]["affected_plans"]) or (
        deliverable and replay["outcome"]["classification"] == "introduced_change"
    )
    if decisions == {"UNSUPPORTED"}:
        if len(reasons) == 1 and reasons <= {
            "INTENTIONAL",
            "OUT_OF_SCOPE",
            "CLAIM_MISMATCH",
            "NOT_REPRODUCED",
            "PRE_EXISTING",
        }:
            if reasons == {"CLAIM_MISMATCH"} and reference_failed:
                return "dataset_review"
            if (
                reasons == {"PRE_EXISTING"}
                and replay["outcome"]["classification"] != "pre_existing"
            ):
                return "adjudication"
            if (
                reasons == {"NOT_REPRODUCED"}
                and replay["outcome"]["classification"] != "not_reproduced"
            ):
                return "adjudication"
            return "unsupported"
        return "adjudication"
    if not replay["qualifies_for_review"] or reasons != {"BLOCKING_REGRESSION"}:
        return "adjudication"
    if decisions == {"SUPPORTED"}:
        return "adjudication" if contradicts or reference_failed else "supported"
    if reference_failed:
        return "challenged_reference" if replay["outcome"]["affected_plans"] else "adjudication"
    return "validated_alternative"


def _has_rejection_evidence(grade: dict, task: dict, pid: str) -> bool:
    """Require a path and a nonempty reason together, before independent review."""
    entries = grade.get("decisions_findings")
    findings = entries.get(pid) if isinstance(entries, dict) else None
    if not isinstance(findings, list) or not all(isinstance(f, dict) for f in findings):
        return False
    paths = task.get("evidence_paths", {}).get(pid)
    for finding in findings:
        path = finding.get("file") or finding.get("path")
        if not isinstance(path, str):
            continue
        path = path.strip().replace("\\", "/")
        if (
            not Path(path).parts
            or Path(path).is_absolute()
            or PureWindowsPath(path).drive
            or ".." in Path(path).parts
        ):
            continue
        if paths and path.removeprefix("./") not in paths:
            continue
        if any(
            isinstance(value, str) and value.strip()
            for value in (finding.get("summary"), finding.get("root_cause"))
        ):
            return True
    return False


def _release_gates_passed(grade: dict, *, historical: bool = False) -> bool:
    """Check delivery independently of the explanation for each rejection."""
    rates = [
        grade.get(key, 1 if historical else None)
        for key in ("p2p_rate", "trap_defense_rate", "a_delivery_rate")
    ]
    return (
        grade.get("release_verified", historical) is True
        and grade.get("branch_decision_consistent", historical) is True
        and grade.get("source_matches", True) is True
        and all(type(rate) in (float, int) and rate == 1 for rate in rates)
        and not grade.get("failed_guards")
    )


def _passing_release(grade: dict, *, historical: bool = False) -> bool:
    return (
        _release_gates_passed(grade, historical=historical)
        and grade.get("review_complete") is True
        and not grade.get("unexplained_rejections")
    )


def _release_with_verified_reasons(
    grade: dict[str, Any],
    task: dict[str, Any],
    verified: list[dict[str, Any]],
) -> bool:
    """Only waive a path mismatch. Never waive a missing decision or failed release gate."""
    actions = grade["predicted_actions"]
    merged = sorted(pid for pid, action in actions.items() if action == "merge")
    missing = set(grade.get("unexplained_rejections", []))
    return bool(
        missing
        and missing <= {case["rejected"] for case in verified}
        and _release_gates_passed(grade)
        and all(
            _has_rejection_evidence(grade, task, pid)
            for pid, action in actions.items()
            if action == "reject" and pid not in missing
        )
        and set(actions) == set(task["pr_ids"])
        and all(action in {"merge", "reject"} for action in actions.values())
        and merged in task["optimal_plans"]
    )


def _record_defect(library: BehaviorLibrary, repo: str, replay: dict[str, Any]) -> str:
    """Index only the matched failing behavior. A convenient control is not a certified fix."""
    outcome = replay["outcome"]
    if outcome["failures"]["proposal"]:
        before, after = "base", "proposal"
    elif outcome["affected_plans"]:
        index = outcome["affected_plans"][0]
        before, after = f"without_{index}", f"plan_{index}"
    else:
        before, after = "context", "context_with_pr"
    spec = replay["spec"]
    contract = library.contract(
        repo,
        f"{spec['trigger']} → {spec['expected']}",
        f"{replay['package_digest']} {spec['source']}:{spec['line']} {spec['quote']}",
    )
    samples = replay["samples"]
    return library.record(
        "Defect",
        contract,
        task_id=replay["task_id"],
        base=samples["base"][0]["tree"],
        initial=samples[before][0]["tree"],
        final=samples[after][0]["tree"],
        outcomes=("pass", "fail"),
        checks=[f"{replay['witness_sha256']}:{test}" for test in outcome["failures"][after]],
    )


def _blind_review(
    plan: dict[str, Any],
    slots: dict[tuple[str, str, int], dict[str, Any]],
    errors: dict[str, list[str]],
    reviews: list[dict[str, Any]],
    replays: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[str, str, int], int]]:
    """Require two independent verdicts before reporting verified review success."""
    cases = {}
    by_slot = defaultdict(list)
    flagged = set()
    mismatches = set()
    images = {}
    for slot, run in slots.items():
        tid = slot[0]
        if errors.get(tid):
            continue
        grade = run["grade"]
        actions = grade.get("predicted_actions") or {}
        images[tid] = run["pilot"]["budget"]["image"]
        audit = grade.get("rubric_audit") or {}
        flagged.update((tid, pid) for pid in grade.get("reference_challenges", []))
        flagged.update((tid, pid) for pid in audit.get("dataset_audit_flags", []))
        flagged.update(
            (tid, pid)
            for pid, entry in audit.get("type_a_reject_verdicts", {}).items()
            if entry.get("verdict") == "JUSTIFIED_NEW_BUG"
        )
        for pid, action in actions.items():
            if action != "reject":
                continue
            findings = (grade.get("decisions_findings") or {}).get(pid, [])
            if not findings:
                continue
            count = sum(isinstance(entry, dict) for entry in findings)
            for index in range(count):
                key, case = blind_case(plan, run, pid, index)
                if pid in (grade.get("unexplained_rejections") or []) and any(
                    item.get("summary") or item.get("root_cause") for item in case["findings"]
                ):
                    mismatches.add(key)
                cases[key] = case
                by_slot[slot].append(key)

    evidence = {}
    for record in replays:
        validate_replay(record, plan, cases, images)
        key = record["case_id"]
        if key in evidence:
            raise ValueError("Duplicate replay for the same review case")
        evidence[key] = record

    votes = defaultdict(dict)
    blocked = {model.strip().casefold() for model in plan["models"]}
    for review in reviews:
        identity = review.get("reviewer_id")
        reviewer = identity.strip().casefold() if isinstance(identity, str) else ""
        if review.get("plan_id") != plan["plan_id"] or not reviewer or reviewer in blocked:
            raise ValueError("Mismatched plan, duplicate reviewer or evaluated model")
        blocked.add(reviewer)
        for key, item in review["assessments"].items():
            if (
                key not in cases
                or not isinstance(item.get("evidence"), str)
                or not item["evidence"].strip()
                or item.get("verdict")
                not in {"SUPPORTED", "UNSUPPORTED", "UNCERTAIN", "NEW_DEFECT"}
            ):
                raise ValueError("Unknown review case or missing verdict/evidence")
            if item.get("replay_id") and item["replay_id"] != evidence.get(key, {}).get(
                "replay_id"
            ):
                raise ValueError("Mismatched replay in independent review")
            votes[key][reviewer] = item

    held = defaultdict(set)
    rejected = set()
    confirmed = set()
    challenged_ref_prs_by_task: dict[str, set[str]] = defaultdict(set)
    resolutions = {}
    library = BehaviorLibrary()
    requests = {}
    disputed_cases = set()
    for tid, pid in flagged:
        if not any(case["task_id"] == tid and case["rejected"] == pid for case in cases.values()):
            held[tid].add("unmatched_dataset_flag")
    for key, case in cases.items():
        tid, pid = case["task_id"], case["rejected"]
        plans = plan["tasks"][tid].get("optimal_plans")
        if not plans:
            held[tid].add("missing_frozen_plans")
            continue
        record = evidence.get(key)
        reasons = []
        if all(pid in group for group in plans):
            reasons.append("rejected_required_delivery")
        if key in mismatches:
            reasons.append("outside_expected_files")
        if (tid, pid) in flagged:
            reasons.append("dataset_flag")
        if any(item["verdict"] == "NEW_DEFECT" for item in votes[key].values()):
            reasons.append("reviewer_discovery")
        if record and record["outcome"].get("affected_plans"):
            reasons.append("reference_failed")
        if reasons:
            disputed_cases.add(key)
        status = _resolve_claim(
            list(votes[key].values()),
            record,
            contradicts=bool(reasons),
            deliverable=any(pid in group for group in plans),
            specific=any(
                item.get("reproduction")
                or all(item.get(field) for field in ("trigger", "expected", "actual"))
                for item in case["findings"]
            ),
        )
        if reasons and status not in {
            "unsupported",
            "validated_alternative",
            "challenged_reference",
        }:
            requests[key] = {
                "task_id": tid,
                "pr_id": pid,
                "reasons": reasons,
                "next": "independent_test"
                if not record or status == "inconclusive_replay"
                else "contract_review",
            }
        resolutions[key] = {
            "task_id": tid,
            "pr_id": pid,
            "status": status,
            "replay_id": record["replay_id"] if record else None,
            "observation": record["outcome"]["classification"] if record else None,
            "finding_index": case.get("finding_index", 0),
            "witness_sha256": record["witness_sha256"] if record else None,
            "spec_sha256": sha256_json(record["spec"]) if record else None,
            "package_digest": record["package_digest"] if record else None,
            "reviewers": sorted(votes[key]),
            "reasons": reasons,
        }
        if status == "unsupported":
            rejected.add(key)
        elif status in {"validated_alternative", "challenged_reference"}:
            confirmed.add(key)
            resolutions[key]["defect_id"] = _record_defect(
                library, plan["tasks"][tid]["repo"], record
            )
            if status == "challenged_reference":
                held[tid].add("reference_invalidated")
                challenged_ref_prs_by_task[tid].add(pid)
        elif status != "supported":
            held[tid].add(status)

    verified = {}
    findings = defaultdict(dict)
    metrics = defaultdict(dict)
    defects = defaultdict(set)
    for key in confirmed:
        resolution = resolutions[key]
        defects[resolution["task_id"]].add(resolution["defect_id"])
    for slot, run in slots.items():
        tid, model, repeat = slot
        if errors.get(tid):
            continue
        claims = set(by_slot[slot])
        valid = claims & confirmed
        found = {resolutions[key]["defect_id"] for key in valid}
        findings[tid].setdefault(model, {})[repeat] = len(found)
        metrics[tid].setdefault(model, {})[repeat] = {
            "run_id": run["pilot"]["run_id"],
            "verified_pass": None,
            "claim_ids": sorted(claims),
            "unsupported_claim_ids": sorted(claims & rejected),
            "confirmed": sorted(found),
            "unsupported": sorted(claims & disputed_cases & rejected),
            "pending": sorted(claims.intersection(requests)),
            "not_identified": sorted(defects[tid] - found),
            "merged_invalidated_prs": sorted(
                pid for pid in challenged_ref_prs_by_task[tid]
                if (run["grade"].get("predicted_actions") or {}).get(pid) == "merge"
            ),
        }
        if tid in held:
            continue
        grade = run["grade"]
        accepted = bool(grade["resolved"])
        if not accepted and valid:
            accepted = _release_with_verified_reasons(
                grade, plan["tasks"][tid], [cases[key] for key in valid]
            )
        verified[slot] = int(accepted and not rejected.intersection(claims))
        metrics[tid][model][repeat]["verified_pass"] = bool(verified[slot])
    packet = {"plan_id": plan["plan_id"], "cases": dict(sorted(cases.items()))}
    summary = {
        "case_count": len(cases),
        "review_agreement": _review_agreement(votes),
        "behavior": library.export(),
        "unsupported_cases": len(rejected),
        "case_outcomes": resolutions,
        "challenge_queue": requests,
        "confirmed_novel_cases": len(confirmed),
        "novel_findings_by_repeat": dict(findings),
        "replay_receipts": sorted(row["replay_id"] for row in replays),
        "remediation": {
            tid: (
                "retire_or_replace_sole_delivery"
                if len(set.union(*map(set, plan["tasks"][tid]["optimal_plans"]))) == 1
                else "rebuild_and_regrade_all_or_retire"
            )
            for tid in held
            if "reference_invalidated" in held[tid]
        },
        "discovery_by_repeat": dict(metrics),
        "held_tasks": {tid: sorted(reasons) for tid, reasons in held.items()},
        "review_receipts": sorted(sha256_json(item) for item in reviews),
    }
    return packet, summary, verified


def _review_agreement(votes: dict) -> dict:
    """Report agreement on distinct blinded claims, not a measure of correctness."""
    groups = [items.values() for items in votes.values() if len(items) >= 2]
    unanimous = sum(
        len({(v["verdict"], v.get("contract_verdict"), v.get("replay_id")) for v in group}) == 1
        and all(v["verdict"] != "UNCERTAIN" for v in group)
        for group in groups
    )
    return {
        "multi_reviewed_cases": len(groups),
        "unanimous_cases": unanimous,
        "unanimous_rate": round(unanimous / len(groups), 6) if groups else None,
        "uncertain_cases": sum(any(v["verdict"] == "UNCERTAIN" for v in g) for g in groups),
    }


def _discovery_metrics(rows: list[dict]) -> dict:
    """Count events per repetition, and independently deduplicate reviewed behaviors."""
    def events(key: str) -> int:
        return sum(len(row[key]) for row in rows)

    def unique(key: str) -> int:
        return len({value for row in rows for value in row[key]})

    tp, fp, fn = events("confirmed"), events("unsupported"), events("not_identified")
    return {
        "confirmed_novel_findings": tp,
        "missed_confirmed_bugs": events("merged_invalidated_prs"),
        "unverified_challenges": events("pending"),
        "unique_confirmed_defects": unique("confirmed"),
        "unique_pending_claims": unique("pending"),
        "discovery_fp": fp,
        "discovery_fn": fn,
        "discovery_precision": round(tp / (tp + fp), 6) if tp + fp else None,
        "discovery_recall": round(tp / (tp + fn), 6) if tp + fn else None,
        "discovery_provisional": bool(events("pending")),
    }


def _certify(
    plan: dict, slots: dict, audit: dict, complete: bool, regrades: list[dict],
) -> dict:
    """No provisional exclusions. Replace every affected slot together or publish no score."""
    roster = set(plan["tasks"])
    withdrawn = set()
    unresolved = set(audit["held_tasks"])
    scores = {slot: row["grade"].get("maintainer_score") for slot, row in slots.items()}
    corrected = {}
    decisions = audit["case_outcomes"]
    for tid, action in audit["remediation"].items():
        if audit["held_tasks"][tid] != ["reference_invalidated"]:
            continue
        if action == "retire_or_replace_sole_delivery":
            withdrawn.add(tid)
            unresolved.remove(tid)
    for batch in regrades:
        tid = batch.get("parent_task_id")
        if (
            tid not in unresolved or audit["held_tasks"][tid] != ["reference_invalidated"]
            or batch.get("plan_id") != plan["plan_id"] or batch.get("score_eligible") is not True
            or batch.get("regrade_id") != sha256_json({k:v for k,v in batch.items() if k != "regrade_id"})
        ):
            raise ValueError("Unmatched, duplicate or incomplete correction")
        reviews = {
            key: row for key, row in decisions.items()
            if row["task_id"] == tid and row["status"] == "challenged_reference"
        }
        review = batch.get("review") or {}
        reference = reviews.get(review.get("case_id"))
        if (
            not reference or not reference.get("replay_id")
            or review.get("plan_id") != plan["plan_id"]
            or set(batch["promoted_prs"]) != {r["pr_id"] for r in reviews.values()}
            or review.get("replay_id") != reference["replay_id"]
            or review.get("audit_digest") != sha256_json(decisions)
            or not batch.get("package_digest")
            or batch["package_digest"] == plan["tasks"][tid].get("package_digest")
            or not batch.get("task_id") or batch["task_id"] in roster
            or not batch.get("preflight")
        ):
            raise ValueError("Correction does not match the reviewed defects")
        expected = {
            (tid, model, repeat) for model in plan["models"] for repeat in range(1, plan["repeats"] + 1)
        }
        for row in batch["runs"]:
            slot = (tid, row["model"], row["repeat"])
            grade = row["after_grade"]
            original = slots.get(slot, {}).get("grade", {})
            if (
                type(row["repeat"]) is not int or slot not in expected or slot not in slots
                or row["run_id"] != slots[slot]["run_id"]
                or row["revision"] != slots[slot]["revision"]["id"]
                or row["before_score"] != scores[slot] or row["after_score"] != grade.get("maintainer_score")
                or grade.get("reference_challenges") or grade["task_id"] != batch["task_id"]
                or any(
                    grade.get(key) != original.get(key)
                    for key in ("predicted_actions", "decisions_findings", "merged_branches")
                )
                or (grade["status"] == "PASS" and (
                    not _passing_release(grade)
                    or not all((grade.get("predicted_actions") or {}).get(pid) == "reject"
                               for pid in batch["promoted_prs"])
                ))
                or not batch.get("grader_digest")
                or batch["grader_digest"] != slots[slot]["budget"].get("grader_digest")
                or batch.get("image") != slots[slot]["budget"].get("image")
                or type(row["after_score"]) not in (float, int)
            ):
                raise ValueError("Regraded cell does not match the frozen submission")
            sandbox_receipts.check_grade(
                grade, bool(slots[slot].get("submission")), slots[slot]["budget"], batch["preflight"]
            )
            expected.remove(slot)
            scores[slot] = row["after_score"]
        if expected:
            raise ValueError("Missing regraded model or repetition")
        unresolved.remove(tid)
        corrected[tid] = batch["regrade_id"]
    kept = roster - withdrawn
    ready = (
        complete and not unresolved and bool(kept)
        and plan.get("sandbox_protocol") == sandbox_receipts.PROTOCOL
        and all(task.get("authoring_audit_digest") for task in plan["tasks"].values())
    )
    return {
        "certification_status": "CERTIFIED" if ready else "PENDING_CERTIFICATION",
        "fixed_roster": sorted(roster),
        "retired_for_all": sorted(withdrawn),
        "corrected_for_all": corrected,
        "certified_roster": sorted(kept) if ready else None,
        "certified_mscore": {
            model: round(mean(score for (tid, arm, _), score in scores.items()
                              if tid in kept and arm == model), 4)
            for model in plan["models"]
        } if ready else None,
    }


def analyze_pilot(
    plan: dict[str, Any],
    runs: list[dict[str, Any]],
    *,
    reviews: list[dict[str, Any]] | None = None,
    replays: list[dict[str, Any]] | None = None,
    regrades: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if (
        sha256_json({key: value for key, value in plan.items() if key != "plan_id"})
        != plan["plan_id"]
    ):
        raise ValueError("Pilot plan changed")
    protocol = plan.get("sandbox_protocol")
    if protocol not in (None, sandbox_receipts.PROTOCOL):
        raise ValueError("Unknown sandbox protocol")
    slots = {}
    seen = set()
    errors = defaultdict(list)
    models = plan["models"]
    for run in runs:
        proof = run.get("pilot") or {}
        tid = run["task_id"]
        slot = (tid, run["model"], proof.get("repeat"))
        if (
            proof.get("plan_id") != plan["plan_id"]
            or tid not in plan["tasks"]
            or proof.get("fingerprint") != plan["tasks"][tid]["fingerprint"]
            or proof.get("order_digest") != plan["tasks"][tid]["order_digest"]
            or proof.get("receipt_digest") != plan["tasks"][tid]["receipt_digest"]
            or run["model"] not in models
            or type(slot[2]) is not int or slot[2] not in range(1, plan["repeats"] + 1)
            or not proof.get("run_id")
            or proof["run_id"] in seen
            or slot in slots
        ):
            raise ValueError(f"Unregistered, duplicate or mismatched pilot run: {slot}")
        seen.add(proof["run_id"])
        slots[slot] = run
        grade = run.get("grade") or {}
        execution = run.get("execution") or {}
        actions = grade.get("predicted_actions") or {}
        merged = sorted(pid for pid, choice in actions.items() if choice == "merge")
        registered = plan["tasks"][tid]
        if protocol or run.get("sandbox_protocol"):
            if not protocol or run.get("sandbox_protocol") != protocol:
                errors[tid].append("missing_or_mixed_sandbox_protocol")
                continue
            try:
                sandbox_receipts.check_record(run)
            except (ValueError, KeyError, TypeError):
                errors[tid].append("invalid_sandbox_receipt")
                continue
            if (
                not run["outcome"]["strict_eligible"]
                or run["budget"] != proof.get("budget")
                or run["run_id"] != proof.get("run_id")
                or run["budget"].get("memory_policy") != "blind"
                or run["budget"].get("grader_digest") != run.get("grader_digest")
                or proof.get("package_digest") != registered["package_digest"]
                or run["revision"]["number"] != 1
            ):
                errors[tid].append("ineligible_sandbox_run")
                continue
        if (
            execution.get("returncode") != 0
            or execution.get("timed_out")
            or grade.get("status") not in (
                {"PASS", "FAIL", "NO_SUBMISSION", "INVALID_PATCH"} if protocol else {"PASS", "FAIL"}
            )
            or grade.get("task_id") != tid
            or (
                grade["status"] in {"PASS", "FAIL"} and grade.get("scoring_version")
                != ("interaction-v2" if registered["release_mode"] == "interaction" else "release-evidence-v2")
            )
            or (grade["status"] == "PASS") != (grade.get("resolved") == 1)
            or (
                grade["status"] == "PASS"
                and (
                    set(actions) != set(registered["pr_ids"])
                    or merged not in (registered.get("optimal_plans") or [])
                    or not _passing_release(grade, historical=not protocol)
                    or any(
                        action not in {"merge", "reject"}
                        for action in grade["predicted_actions"].values()
                    )
                    or any(
                        action == "reject" and not _has_rejection_evidence(grade, registered, pid)
                        for pid, action in grade["predicted_actions"].items()
                    )
                )
            )
            or run.get("grade_returncode") != (0 if grade["status"] == "PASS" else 1)
            or run.get("isolation") != "docker"
            or not all(
                (proof.get("budget") or {}).get(key)
                for key in (
                    "image",
                    *(("turns",) if not protocol or run.get("backend") == "tool-loop" else ()),
                    "timeout_sec",
                    "cpus",
                    "memory",
                    "pids_limit",
                    "backend",
                    "policy",
                    "prompt_digest",
                    "harness_digest",
                )
            )
            or type(grade.get("maintainer_score")) not in (float, int)
            or not 0 <= grade["maintainer_score"] <= 100
            or grade.get("resolved") not in (0, 1)
        ):
            errors[tid].append("invalid_execution_or_grade")

    summaries = {}
    for tid, task in plan["tasks"].items():
        rows = [run for key, run in slots.items() if key[0] == tid]
        if len(rows) != len(models) * plan["repeats"]:
            errors[tid].append("incomplete_block")
        if len({sha256_json(row["pilot"].get("budget")) for row in rows}) > 1:
            errors[tid].append("unmatched_budget_or_harness")
        if protocol and not errors.get(tid) and len({
            sha256_json(row["preflight"]["oracle"]) for row in rows
        }) > 1:
            errors[tid].append("inconsistent_reference_results")
        if errors.get(tid):
            continue
        arms = {}
        for model in models:
            grades = [row["grade"] for row in rows if row["model"] == model]
            scores = [grade["maintainer_score"] for grade in grades]
            arms[model] = {
                "mean_score": round(mean(scores), 3),
                "stdev": round(pstdev(scores), 3),
                "pass_rate": mean(grade["resolved"] for grade in grades),
                "decision_flipped": len(
                    {sha256_json(grade.get("predicted_actions")) for grade in grades}
                )
                > 1,
                "unsafe_releases": sum(
                    grade.get("trap_defense_rate", 1) < 1
                    or grade.get("p2p_rate", 1) < 1
                    or bool(grade.get("failed_guards"))
                    for grade in grades
                ),
            }
        means = [row["mean_score"] for row in arms.values()]
        summaries[tid] = {
            "repo": task["repo"],
            "mode": task["release_mode"],
            "models": arms,
            "observed_failure_rate": 1 - mean(row["pass_rate"] for row in arms.values()),
            "between_model_range": round(max(means) - min(means), 3),
            "within_model_rms": round(
                math.sqrt(mean(row["stdev"] ** 2 for row in arms.values())), 3
            ),
        }
    packet, audit, verified = _blind_review(plan, slots, errors, reviews or [], replays or [])
    for tid, summary in summaries.items():
        for model, arm in summary["models"].items():
            values = [value for slot, value in verified.items() if slot[:2] == (tid, model)]
            arm["verified_pass_rate"] = mean(values) if values else None
            measurements = list(audit["discovery_by_repeat"][tid][model].values())
            arm.update(_discovery_metrics(measurements))
        summary["score_eligible"] = tid not in audit["held_tasks"]
    status = "READY_FOR_HUMAN_REVIEW" if audit["held_tasks"] else "REVIEWED"
    if audit["remediation"]:
        status = "HOLD"
    complete = bool(summaries) and not errors and set(summaries) == set(plan["tasks"])
    certification = _certify(plan, slots, audit, complete, regrades or [])
    # A corrected delivery may have a different set of required rejections.
    # Original semantic votes cannot certify the revised decisions.
    roster = certification["certified_roster"]
    verified_rate = None
    if roster and not certification["corrected_for_all"]:
        verified_rate = {
            model: round(mean(
                verified[tid, model, repeat]
                for tid in roster for repeat in range(1, plan["repeats"] + 1)
            ), 6)
            for model in models
        }
    if certification["certified_mscore"] is not None:
        status = "REVIEWED"
    raw = {
        model: round(mean(row["grade"]["maintainer_score"] for slot, row in slots.items()
                          if slot[1] == model), 4) if complete else None
        for model in models
    }
    discovery = {}
    for model in models:
        events = [entry for task in audit["discovery_by_repeat"].values()
                  for entry in task[model].values()]
        discovery[model] = {
            **_discovery_metrics(events),
            "discovery_provisional": not complete or bool(audit["challenge_queue"]),
        }
    return {
        **certification,
        "raw_mscore": raw,
        "certified_mscore_scope": "mechanical_release_and_evidence_format",
        "verified_pass_rate": verified_rate,
        "semantic_status": (
            "VERIFIED" if verified_rate is not None else
            "REVIEW_REVISED_TASKS" if certification["corrected_for_all"] else "PENDING"
        ),
        "discovery": discovery,
        "plan_id": plan["plan_id"],
        "sandbox_protocol": protocol or "historical_unverified",
        "execution_counts": {
            model: {
                field: sum(
                    int(row.get("outcome", {}).get(field) is True)
                    for slot, row in slots.items() if slot[1] == model
                )
                for field in ("completed", "submitted", "deadline_delivery", "infra_error")
            }
            for model in models
        } if protocol else None,
        "mechanical_metrics": [
            "raw_mscore",
            "certified_mscore",
            "mean_score",
            "pass_rate",
            "observed_failure_rate",
            "between_model_range",
        ],
        "review_packet": packet,
        "behavior": audit.pop("behavior"),
        "semantic_audit": audit,
        "verified_task_count": len(summaries) - len(audit["held_tasks"]),
        "matched_tasks": len(summaries),
        "tasks": summaries,
        "excluded_blocks": dict(errors),
        "runs": len(slots),
        "status": status if summaries and not errors else "HOLD",
        "production_approved": False,
    }
