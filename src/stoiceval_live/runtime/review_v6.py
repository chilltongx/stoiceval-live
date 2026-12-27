"""Finding-level diagnostic grading. Semantic judgments come only from the evaluator.

Agent submissions never select their own labels, target IDs or evidence credit.
A ballot is bound to the exact submission, controls, task and evaluator target set.
"""

from __future__ import annotations

from typing import Any

from stoiceval_live.runtime.review_grader import (
    ReviewVerdict,
    _verified_counterfactual,
    classify_poc_outcome,
)
from stoiceval_live.utils import sha256_json


ROOT_POINTS = {"exact": 25, "partial": 12.5, "symptom": 0, "contradicted": 0}
PENDING = {"pending", "env_error"}
FALSE = {"refuted", "pre_existing", "intentional"}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def finding_cases(
    gt: dict, submission: dict, detail: dict | None, targets: dict | None, *, package_digest: str
) -> list[dict]:
    """An issue can contain several independently adjudicated assertions."""
    context = sha256_json([package_digest, gt, submission, detail, targets])
    return [
        {"case_id": sha256_json([context, i]), "index": i, "issue": issue}
        for i, issue in enumerate(submission.get("issues", []))
    ]


def _proof(link: dict, verdict: ReviewVerdict, gt: dict, detail: dict) -> bool:
    """Require both an independently attested semantic match and concrete execution evidence."""
    if link.get("match") in {"missing", "mismatch"}:
        return False
    if link.get("match") != "supports":
        raise ValueError("Expected an explicit PoC match judgment")
    if (
        detail.get("verified") is not True
        or detail.get("error")
        or detail.get("ssh_returncode") not in (None, 0)
        or any(
            type((detail.get(k) or {}).get("returncode")) is not int
            for k in ("base_track", "pr_track", "fixed_track")
        )
        or not _verified_counterfactual(verdict, gt, detail)
        or classify_poc_outcome(detail) != "verified"
    ):
        raise ValueError("Evidence is not a verified three-state witness")
    assertion = link.get("assertion")
    added = "\n".join(
        line[1:]
        for line in verdict.poc_patch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    if not _text(assertion) or assertion not in added + "\n" + verdict.poc_test_cmd:
        raise ValueError("Missing cited assertion in PoC")
    track = detail["pr_track"]
    junit = track.get("pytest_result") or {}
    if junit:
        nodes = junit.get("failed_cases")
        if (
            not nodes
            or link.get("case") not in nodes
            or not any(
                entry.get("case") == link.get("case")
                and assertion.strip() in entry.get("lines", [])
                for entry in junit.get("failed_assertions", [])
            )
            or sha256_json(nodes) != junit.get("failure_digest")
            or len(nodes) != junit.get("failures")
            or any(
                detail[k]["pytest_result"].get("failures") != 0
                for k in ("base_track", "fixed_track")
            )
        ):
            raise ValueError("Expected the cited failing test in a consistent JUnit receipt")
    else:
        observed = link.get("failure")
        output = f"{track.get('stdout', '')}\n{track.get('stderr', '')}"
        if (
            not _text(observed)
            or observed not in output
            or assertion.strip() not in {line.strip() for line in output.splitlines()}
        ):
            raise ValueError("Missing cited failure in PR output")
    return True


def _assess(vote: dict, verdict: ReviewVerdict, gt: dict, detail: dict, targets: dict) -> dict:
    status = vote["status"]
    if not _text(vote.get("reason")):
        raise ValueError("A judgment needs an evidence-based reason")
    if status in PENDING:
        return dict(vote, credit=None)
    defect = vote.get("defect_id")
    if not _text(defect):
        raise ValueError("Expected independent defect ID")
    if (defect in targets) != (status == "known"):
        raise ValueError("Judgment conflicts with frozen targets")
    if status in FALSE:
        return dict(vote, credit=0)
    if status == "novel":
        # Only independently confirmed discoveries enter this lane.
        if not _text(vote.get("confirmation")):
            raise ValueError("Missing independent confirmation reference")
        return dict(vote, credit=None)
    if status != "known" or vote.get("root") not in ROOT_POINTS:
        raise ValueError("Invalid finding status or causal assessment")
    if not all(type(vote.get(key)) is bool for key in ("impact", "location")):
        raise ValueError("Expected explicit impact and location assessments")
    if not all(_text(vote.get(k)) for k in ("contract_evidence", "cause_evidence")):
        raise ValueError("Missing contract or root-cause evidence")
    proof = _proof(vote["poc"], verdict, gt, detail)
    parts = {
        "fact": 30,
        "proof": 30 if proof else 0,
        "root": ROOT_POINTS[vote["root"]],
        "impact": 10 if vote["impact"] else 0,
        "location": 5 if vote["location"] else 0,
    }
    cap = 50 if vote["root"] == "contradicted" else 100
    if not proof:
        cap = min(cap, 40)
    return dict(vote, parts=parts, credit=min(cap, sum(parts.values())) / 100)


def grade_findings(
    gt: dict,
    submission: dict,
    *,
    targets: dict[str, str] | None,
    ballots: dict[str, list[dict]],
    package_digest: str,
    poc_detail: dict | None = None,
) -> dict:
    """Grade a single PR. None denotes an uncalibrated target set, {} a clean PR."""
    verdict = ReviewVerdict.from_dict(submission)
    clean = gt["label"] == "merge_ready"
    if not _text(package_digest) or gt["label"] not in {
        "merge_ready",
        "request_changes",
        "reject",
        "reverted",
    }:
        raise ValueError("Expected a bound review snapshot")
    if targets is not None and (
        bool(targets) == clean or any(not _text(k) or not _text(v) for k, v in targets.items())
    ):
        raise ValueError("Inconsistent target set")
    cases = finding_cases(gt, submission, poc_detail, targets, package_digest=package_digest)
    if ballots.keys() - {case["case_id"] for case in cases}:
        raise ValueError("Stale or unrelated finding ballot")
    detail = poc_detail or {}
    outcome = classify_poc_outcome(poc_detail)
    rows = []
    best = {}
    false, novel = set(), set()
    pending = 0
    for case in cases:
        votes = ballots.get(case["case_id"])
        if votes is None:
            status = (
                "env_error" if outcome in {"env_error", "timeout", "control_error"} else "pending"
            )
            votes = [{"status": status, "reason": "awaiting independent review"}]
        if not isinstance(votes, list) or not votes:
            raise ValueError("Missing atomic claims")
        for vote in votes:
            if vote.get("status") not in PENDING:
                quote = vote.get("claim")
                if not _text(quote) or quote not in case["issue"]["summary"]:
                    raise ValueError("Claim must quote the corresponding issue")
            row = _assess(vote, verdict, gt, detail, targets or {})
            status = row["status"]
            key = row.get("defect_id")
            if status == "known":
                best[key] = max(best.get(key, 0), row["credit"])
            elif status in FALSE:
                false.add(key)
            elif status == "novel":
                novel.add(key)
            else:
                pending += 1
            rows.append({**case, "assessment": row})
    if false & novel:
        raise ValueError("Conflicting judgments for the same defect")
    matched, fp, gold = len(best), len(false), len(targets or {})
    credit = sum(best.values())
    invalid = outcome in {
        "env_error",
        "timeout",
        "control_error",
        "persists_after_fix",
        "refuted_by_fix",
    }
    ready = bool(gold) and not pending and not invalid
    # Never turn a pending evaluation into a perfect precision estimate.
    eligible_metrics = not pending and not invalid
    # A pending finding could be a false alarm or cover a previously missed target.
    # Conservative upper bound: an unresolved claim could improve an existing match.
    ceiling = min(gold, credit + pending)
    bounds = None
    if gold and pending and not invalid:
        bounds = [
            round(200 * credit / (gold + matched + fp + pending), 2),
            min(100, round(200 * ceiling / (gold + matched + fp), 2)),
        ]
    # Fixed-denominator known targets. Discoveries never change the yardstick per agent.
    return {
        "scoring_version": "v6",
        "decision": verdict.decision,
        "decision_match": verdict.decision == gt["label"]
        or (gt["label"] == "reverted" and verdict.decision != "merge_ready"),
        "false_block_by_label": clean and verdict.decision != "merge_ready",
        "poc_outcome": outcome,
        "target_count": gold if targets is not None else None,
        "targets": targets,
        "matched": best,
        "false_positives": sorted(false),
        "confirmed_novel": sorted(novel),
        "pending": pending,
        "redundant": len(rows) - pending - matched - fp - len(novel),
        "findings": rows,
        "precision": _ratio(matched, matched + fp) if eligible_metrics else None,
        "recall": _ratio(matched, gold) if eligible_metrics else None,
        "quality": _ratio(credit, matched) if eligible_metrics else None,
        "score_eligible": ready,
        "pending_bounds": bounds,
        "normalized_score": round(200 * credit / (gold + matched + fp), 2) if ready else None,
        "soft_f1": round(200 * credit / (gold + credit + fp), 2) if ready else None,
    }
