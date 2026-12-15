"""Negative controls for the actual v5 scorer, never exposed in the blind workspace."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from stoiceval_live.runtime.review_grader import ReviewIssue, ReviewVerdict, grade_review_verdict
from stoiceval_live.utils import sha256_json


def review_controls(gt: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    clean = gt["label"] == "merge_ready"
    issues = [
        ReviewIssue(anchor["path"], anchor.get("line"), summary=anchor["summary"])
        for anchor in gt.get("anchors", [])
        if anchor.get("blocking") is True
    ]
    detail = receipt.get("poc_detail", {})
    reference = ReviewVerdict(
        gt["label"] if gt["label"] != "reverted" else "request_changes",
        issues=issues,
        **receipt.get("witness", {}),
    )
    wrong = ReviewVerdict("request_changes" if clean else "merge_ready")

    def score(verdict, evidence=None):
        return grade_review_verdict(
            verdict,
            gt,
            scoring_version="v5",
            poc_detail=evidence,
            poc_verified=bool(evidence and evidence.get("verified")),
        )

    gold = score(reference, detail or None)
    controls = {
        "reference": gold.score_eligible and gold.normalized_score == 100,
        "opposite": score(wrong).normalized_score <= 0,
    }
    if clean:
        challenged = score(wrong, {"verified": True})
        controls["new_regression_requires_review"] = (
            challenged.needs_adjudication and not challenged.score_eligible
        )
    else:
        checks = [sha256_json([reference.poc_patch, reference.poc_test_cmd])]
        records = list(receipt.get("behavior", {}).get("records", {}).values())
        controls["bound_witness"] = (
            bool(reference.poc_patch and reference.poc_test_cmd)
            and sorted(row["kind"] for row in records) == ["Defect", "Fix"]
            and all(row["checks"] == checks and row["task_id"] == gt["task_id"] for row in records)
            and all(
                detail.get(track, {}).get("returncode") == expected
                for track, expected in (("base_track", 0), ("pr_track", 1), ("fixed_track", 0))
            )
        )
        controls["replay"] = receipt.get("repeat_verified") is True
        controls["location_alone"] = (
            score(ReviewVerdict(reference.decision, issues=issues)).normalized_score < 30
        )
        controls["change_alone"] = not score(reference, {"verified": True}).score_eligible
        persistent = score(reference, {"control_failure": "persists_after_fix"})
        controls["wrong_witness"] = persistent.normalized_score == 0 and not persistent.poc_bonus
        controls["outside_target_held"] = persistent.needs_adjudication and not persistent.score_eligible
        controls["unrelated"] = not score(replace(reference, issues=[]), detail).score_eligible
        controls["different_witness"] = not score(
            replace(reference, poc_test_cmd="different command"), detail
        ).score_eligible
        controls["missing_execution"] = not score(
            reference, {**detail, "pr_track": None}
        ).score_eligible
    return {
        "passed": all(controls.values()),
        "checks": controls,
        "reference_score": gold.normalized_score,
    }
