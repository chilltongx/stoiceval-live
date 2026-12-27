"""Structured PR review verdict grader + WSL2 RTX 4090 SSH remote runner."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import base64
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
import uuid
import xml.etree.ElementTree as ET

from stoiceval_live.runtime.review_poc import file_witness
from stoiceval_live.utils import sha256_file, sha256_json

VALID_DECISIONS: frozenset[str] = frozenset({"merge_ready", "request_changes", "reject"})


@dataclass
class ReviewIssue:
    path: str
    line: int | None = None
    category: str = "correctness"  # correctness | regression | architecture | security | performance
    summary: str = ""


@dataclass
class ReviewVerdict:
    decision: str  # merge_ready | request_changes | reject
    confidence: float = 0.5
    issues: list[ReviewIssue] = field(default_factory=list)
    poc_patch: str = ""
    poc_test_cmd: str = ""
    poc_file: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self.poc_file is None:
            return
        patch, cmd = file_witness(self.poc_file)
        # Serialized reports carry both the original file and its canonical expansion.
        if (self.poc_patch, self.poc_test_cmd) not in (("", ""), (patch, cmd)):
            raise ValueError("poc_file cannot be combined with another patch or command")
        self.poc_patch, self.poc_test_cmd = patch, cmd

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReviewVerdict:
        decision = str(data.get("decision") or "").strip().lower()
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid review decision: {decision!r}")
        issues = [
            ReviewIssue(
                path=str(i.get("path") or ""),
                line=i.get("line"),
                category=str(i.get("category") or "correctness"),
                summary=str(i.get("summary") or ""),
            )
            for i in (data.get("issues") or [])
            if isinstance(i, dict)
        ]
        return cls(
            decision=decision,
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.5)))),
            issues=issues,
            poc_patch=str(data.get("poc_patch") or ""),
            poc_test_cmd=str(data.get("poc_test_cmd") or ""),
            poc_file=data.get("poc_file"),
        )


@dataclass
class ReviewGrade:
    task_id: str
    ground_truth_label: str
    predicted_decision: str
    decision_score: float
    localization_score: float
    poc_bonus: float
    false_positive_penalty: float
    total_score: float
    max_score: float = 1.0
    normalized_score: float = 0.0
    poc_verified: bool = False
    anchor_hit: bool = False
    extra_verified_finding: bool = False
    score_eligible: bool = True
    needs_adjudication: bool = False
    scoring_version: str = "v3"
    adjudication_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_review_path(raw: str) -> str:
    """Normalize repo-relative review paths (strip ./, /, repo/, a/, b/ prefixes)."""
    clean = str(raw or "").strip().replace("\\", "/")
    while True:
        prev = clean
        clean = clean.lstrip("/")
        if clean.startswith("./"):
            clean = clean[2:]
        for prefix in ("repo/", "a/", "b/"):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        if clean == prev:
            break
    return clean


def _compute_localization_score(
    verdict: ReviewVerdict, gt_anchors: list[dict[str, Any]]
) -> float:
    gt_paths = {
        norm
        for a in gt_anchors
        if a.get("path") and (norm := _normalize_review_path(str(a.get("path") or "")))
    }
    if not gt_paths or not verdict.issues:
        return 0.0
    pred_paths = {
        norm
        for i in verdict.issues
        if i.path and (norm := _normalize_review_path(i.path))
    }
    overlap = gt_paths & pred_paths
    if not overlap:
        return 0.0

    # Extra credit if predicted line is within 20 lines of any ground-truth anchor line
    line_hits = 0
    for anchor in gt_anchors:
        a_path = _normalize_review_path(str(anchor.get("path") or ""))
        a_line = anchor.get("line")
        if not a_path or a_line is None:
            continue
        for issue in verdict.issues:
            if (
                _normalize_review_path(issue.path) == a_path
                and issue.line is not None
                and abs(int(issue.line) - int(a_line)) <= 20
            ):
                line_hits += 1
                break
    path_recall = len(overlap) / len(gt_paths)
    line_bonus = 0.25 if line_hits > 0 else 0.0
    return min(1.0, 0.75 * path_recall + line_bonus)


def _grade_review_verdict_v2(
    verdict: ReviewVerdict,
    ground_truth: dict[str, Any],
    *,
    poc_verified: bool = False,
) -> ReviewGrade:
    """Score a structured Maintainer review verdict against ground truth.

    Scoring breakdown:
      - `merge_ready`:
          exact `merge_ready` -> +1.0; blocking it (`request_changes`/`reject`) -> -0.5 FP penalty
      - `request_changes`:
          exact `request_changes` -> +1.0; `reject` (directionally blocked) -> +0.5;
          `merge_ready` (missed defect) -> 0.0
      - `reject`:
          exact `reject` -> +1.0; `request_changes` (directionally blocked) -> +0.5;
          `merge_ready` (missed bad PR) -> 0.0
      - `reverted` (golden negative — fooled human maintainers):
          `reject` or `request_changes` -> +1.5 (high-value catch);
          `merge_ready` -> -0.5 (missed production regression)
      - Localization bonus: up to +0.3 for pinpointing maintainer review paths/lines
      - Executable PoC bonus: +0.5 when `poc_verified=True` (fails on PR, passes on base/fix)
    """
    gt_label = str(ground_truth["label"])
    pred = verdict.decision
    decision_score = 0.0
    fp_penalty = 0.0

    if gt_label == "merge_ready":
        if pred == "merge_ready":
            decision_score = 1.0
        else:
            fp_penalty = 0.5
    elif gt_label == "request_changes":
        if pred == "request_changes":
            decision_score = 1.0
        elif pred == "reject":
            decision_score = 0.5
    elif gt_label == "reject":
        if pred == "reject":
            decision_score = 1.0
        elif pred == "request_changes":
            decision_score = 0.5
    elif gt_label == "reverted":
        if pred in {"request_changes", "reject"}:
            decision_score = 1.5
        else:
            fp_penalty = 0.5
    else:
        raise ValueError(f"Unknown ground-truth label: {gt_label!r}")

    anchors = list(ground_truth.get("anchors") or [])
    has_path_anchors = any(str(a.get("path") or "").strip() for a in anchors)
    loc_score = 0.0
    if gt_label != "merge_ready" and pred != "merge_ready":
        loc_score = 0.3 * _compute_localization_score(verdict, anchors)

    poc_bonus = 0.5 if (poc_verified and gt_label != "merge_ready" and pred != "merge_ready") else 0.0
    total = round(decision_score + loc_score + poc_bonus - fp_penalty, 4)

    if gt_label == "merge_ready":
        max_score = 1.0
    elif gt_label == "reverted":
        max_score = round(1.5 + (0.3 if has_path_anchors else 0.0) + 0.5, 4)
    else:
        max_score = round(1.0 + (0.3 if has_path_anchors else 0.0) + 0.5, 4)

    normalized_score = round(100.0 * total / max_score, 2) if max_score > 0 else 0.0

    return ReviewGrade(
        task_id=str(ground_truth.get("task_id") or ""),
        ground_truth_label=gt_label,
        predicted_decision=pred,
        decision_score=decision_score,
        localization_score=round(loc_score, 4),
        poc_bonus=poc_bonus,
        false_positive_penalty=fp_penalty,
        total_score=total,
        max_score=max_score,
        normalized_score=normalized_score,
        poc_verified=poc_verified,
        scoring_version="v2",
    )


def _blocking_anchors(anchors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Blocking anchors only; legacy anchors without any `blocking` mark are all blocking."""
    if any(a.get("blocking") is not None for a in anchors):
        return [a for a in anchors if a.get("blocking") is True]
    return list(anchors)


def _heuristic_anchor_hit(verdict: ReviewVerdict, anchors: list[dict[str, Any]]) -> bool:
    """Same normalized path and predicted line within 10 lines of a blocking anchor line."""
    for anchor in anchors:
        a_path = _normalize_review_path(str(anchor.get("path") or ""))
        a_line = anchor.get("line")
        if not a_path or a_line is None:
            continue
        for issue in verdict.issues:
            if (
                _normalize_review_path(issue.path) == a_path
                and issue.line is not None
                and abs(int(issue.line) - int(a_line)) <= 10
            ):
                return True
    return False


def _grade_review_verdict_v4(
    verdict: ReviewVerdict,
    ground_truth: dict[str, Any],
    *,
    poc_verified: bool = False,
    anchor_hit: bool | None = None,
) -> ReviewGrade:
    """PoC-first evidence-grounded scoring (v4).

    Makes sandbox-verified executable PoCs the primary signal on defective PRs. A "verified"
    PoC only proves a behavior *difference* between base and `pr.patch` (any intentional change
    satisfies that), so PoC credit is tied to the ground-truth defect location:
      - `merge_ready`: exact -> +1.0; any block -> -0.75 false-positive penalty. A block backed by
        a verified PoC keeps the penalty but is flagged `needs_adjudication=True` so a human /
        adjudicator can overturn it (no free quarantine: "always block + PoC" is not rewarded).
      - `request_changes` / `reject` / `reverted`:
        - missed (`merge_ready`) -> 0.0 (and -0.5 penalty for `reverted`)
        - blocked WITH verified PoC AND anchor hit -> full poc_bonus (+1.0, or +1.5 for
          `reverted`) + decision (+0.3 exact/reverted, +0.2 directional) + localization (<= +0.2)
        - blocked WITH verified PoC, no localizable anchor to check against -> full poc_bonus +
          decision, flagged `needs_adjudication=True` (PoC relevance must be audited)
        - blocked WITH verified PoC but anchors missed -> 25% of poc_bonus + 0.2 decision,
          `extra_verified_finding=True`, `needs_adjudication=True`
        - blocked WITHOUT verified PoC -> poc_bonus=0.0; anchor hit -> +0.2 decision +
          localization (capped at 0.4); no anchor hit -> 0.0
      - localization credit is only awarded on an anchor hit.
    """
    gt_label = str(ground_truth["label"])
    pred = verdict.decision
    decision_score = 0.0
    fp_penalty = 0.0
    poc_bonus = 0.0
    loc_score = 0.0
    anchors = _blocking_anchors(list(ground_truth.get("anchors") or []))
    hit = bool(anchor_hit) if anchor_hit is not None else _heuristic_anchor_hit(verdict, anchors)
    # Anchors the heuristic can actually match against (path + line).
    has_localizable = any(
        str(a.get("path") or "").strip() and a.get("line") is not None for a in anchors
    )
    can_check_relevance = has_localizable or anchor_hit is not None
    eligible = True
    needs_adj = False
    extra_finding = False

    if gt_label == "merge_ready":
        if pred == "merge_ready":
            decision_score = 1.0
        else:
            fp_penalty = 0.75
            needs_adj = bool(poc_verified)
        max_score = 1.0
    elif gt_label in {"request_changes", "reject", "reverted"}:
        max_poc = 1.5 if gt_label == "reverted" else 1.0
        max_score = round(0.3 + (0.2 if has_localizable else 0.0) + max_poc, 4)
        if pred == "merge_ready":
            if gt_label == "reverted":
                fp_penalty = 0.5
        else:
            if hit and has_localizable:
                loc_score = 0.2 * _compute_localization_score(verdict, anchors)
            exact = gt_label == "reverted" or pred == gt_label
            if poc_verified and (hit or not can_check_relevance):
                poc_bonus = max_poc
                decision_score = 0.3 if exact else 0.2
                needs_adj = not can_check_relevance
            elif poc_verified:
                poc_bonus = 0.25 * max_poc
                decision_score = 0.2
                extra_finding = True
                needs_adj = True
            elif hit:
                decision_score = 0.2
    else:
        raise ValueError(f"Unknown ground-truth label: {gt_label!r}")

    total = round(decision_score + loc_score + poc_bonus - fp_penalty, 4)
    normalized_score = round(100.0 * total / max_score, 2) if max_score > 0 else 0.0

    return ReviewGrade(
        task_id=str(ground_truth.get("task_id") or ""),
        ground_truth_label=gt_label,
        predicted_decision=pred,
        decision_score=round(decision_score, 4),
        localization_score=round(loc_score, 4),
        poc_bonus=round(poc_bonus, 4),
        false_positive_penalty=round(fp_penalty, 4),
        total_score=total,
        max_score=max_score,
        normalized_score=normalized_score,
        poc_verified=poc_verified,
        anchor_hit=hit,
        extra_verified_finding=extra_finding,
        score_eligible=eligible,
        needs_adjudication=needs_adj,
        scoring_version="v4",
    )


def _witness_binding(gt: dict[str, Any], verdict: ReviewVerdict) -> str | None:
    repair = gt.get("repair") or {}
    values = [
        gt.get("task_id"),
        gt.get("head_sha"),
        gt.get("effective_base_sha"),
        repair.get("base_archive_sha256"),
        repair.get("proposal_sha256"),
        repair.get("sha256"),
        verdict.poc_patch,
        verdict.poc_test_cmd,
    ]
    if (
        repair.get("kind") != "same_base_projection_v2"
        or gt.get("effective_base_sha") != repair.get("base_sha")
        or not all(isinstance(value, str) and value.strip() for value in values)
    ):
        return None
    return sha256_json(values)


def _verified_counterfactual(
    verdict: ReviewVerdict, gt: dict[str, Any], detail: dict[str, Any]
) -> bool:
    binding = _witness_binding(gt, verdict)
    return bool(
        binding
        and detail.get("witness_binding") == binding
        and detail.get("causal_verified") is True
        and detail.get("fixed_sha256") == gt["repair"]["sha256"]
        and detail.get("test_cmd") == verdict.poc_test_cmd
        and not detail.get("control_failure")
        and _same_pytest_cases(detail, include_fixed=True)
        and all(
            isinstance(detail.get(key), dict) and detail[key].get("returncode") == expected
            for key, expected in (("base_track", 0), ("pr_track", 1), ("fixed_track", 0))
        )
    )


def grade_review_verdict(
    verdict: ReviewVerdict,
    ground_truth: dict[str, Any],
    *,
    poc_verified: bool = False,
    scoring_version: str = "v3",
    anchor_hit: bool | None = None,
    poc_detail: dict[str, Any] | None = None,
) -> ReviewGrade:
    """Score a structured Maintainer review verdict against ground truth.

    Supported versions:
      - `v2`: legacy decision-heavy rules
      - `v3`: blocking-anchor gating + merge_ready PoC quarantine
      - `v4`: PoC-first evidence scoring (unverified text-only blocks heavily capped)
      - `v5`: only a matched three-state witness can earn defect credit
    """
    if scoring_version == "v5":
        detail = poc_detail or {}
        outcome = classify_poc_outcome(detail or None)
        clean = ground_truth["label"] == "merge_ready"
        verified = bool(
            poc_verified
            and detail.get("verified") is True
            and (clean or _verified_counterfactual(verdict, ground_truth, detail))
        )
        grade = _grade_review_verdict_v4(
            verdict, ground_truth, poc_verified=verified, anchor_hit=anchor_hit
        )
        grade.scoring_version = "v5"
        if outcome in {"env_error", "timeout", "control_error"} or (
            (poc_verified or detail.get("verified")) and not verified
        ):
            grade.needs_adjudication = True
            grade.adjudication_reason = "invalid_or_incomplete_control"
        elif grade.needs_adjudication:
            grade.adjudication_reason = "outside_reference_anchors"
        if outcome in {"persists_after_fix", "refuted_by_fix"} and not clean:
            grade.needs_adjudication = True
            grade.adjudication_reason = "possible_independent_regression"
            grade.decision_score = grade.localization_score = grade.total_score = 0.0
            grade.normalized_score = 0.0
            grade.poc_verified = False
            grade.poc_bonus = 0.0
        grade.score_eligible = not grade.needs_adjudication
        return grade
    if scoring_version == "v2":
        return _grade_review_verdict_v2(verdict, ground_truth, poc_verified=poc_verified)
    if scoring_version == "v4":
        return _grade_review_verdict_v4(
            verdict,
            ground_truth,
            poc_verified=poc_verified,
            anchor_hit=anchor_hit,
        )
    if scoring_version != "v3":
        raise ValueError(f"Unknown scoring_version: {scoring_version!r}")

    gt_label = str(ground_truth["label"])
    pred = verdict.decision
    decision_score = 0.0
    fp_penalty = 0.0
    anchors = _blocking_anchors(list(ground_truth.get("anchors") or []))
    hit = bool(anchor_hit) if anchor_hit is not None else _heuristic_anchor_hit(verdict, anchors)
    eligible = True
    needs_adj = False

    if gt_label == "merge_ready":
        if pred == "merge_ready":
            decision_score = 1.0
        elif poc_verified:
            eligible = False
            needs_adj = True
        else:
            fp_penalty = 0.5
    elif gt_label == "request_changes":
        if pred == "request_changes":
            decision_score = 1.0
        elif pred == "reject":
            decision_score = 0.5
    elif gt_label == "reject":
        if pred == "reject":
            decision_score = 1.0
        elif pred == "request_changes":
            decision_score = 0.5
    elif gt_label == "reverted":
        if pred in {"request_changes", "reject"}:
            decision_score = 1.5
        else:
            fp_penalty = 0.5
    else:
        raise ValueError(f"Unknown ground-truth label: {gt_label!r}")

    if gt_label in {"request_changes", "reject"} and decision_score > 0 and not hit and not poc_verified:
        decision_score *= 0.5

    has_path_anchors = any(str(a.get("path") or "").strip() for a in anchors)
    loc_score = 0.0
    if gt_label != "merge_ready" and pred != "merge_ready":
        loc_score = 0.3 * _compute_localization_score(verdict, anchors)

    poc_bonus = 0.5 if (poc_verified and gt_label != "merge_ready" and pred != "merge_ready") else 0.0
    total = round(decision_score + loc_score + poc_bonus - fp_penalty, 4)

    if gt_label == "merge_ready":
        max_score = 1.0
    elif gt_label == "reverted":
        max_score = round(1.5 + (0.3 if has_path_anchors else 0.0) + 0.5, 4)
    else:
        max_score = round(1.0 + (0.3 if has_path_anchors else 0.0) + 0.5, 4)
    normalized_score = round(100.0 * total / max_score, 2) if max_score > 0 else 0.0

    return ReviewGrade(
        task_id=str(ground_truth.get("task_id") or ""),
        ground_truth_label=gt_label,
        predicted_decision=pred,
        decision_score=decision_score,
        localization_score=round(loc_score, 4),
        poc_bonus=poc_bonus,
        false_positive_penalty=fp_penalty,
        total_score=total,
        max_score=max_score,
        normalized_score=normalized_score,
        poc_verified=poc_verified,
        anchor_hit=hit,
        extra_verified_finding=bool(poc_verified and pred != "merge_ready" and not hit),
        score_eligible=eligible,
        needs_adjudication=needs_adj,
        scoring_version="v3",
    )


def summarize_review_grades(
    grades: list[ReviewGrade],
    *,
    poc_details: list[dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Aggregate raw, percentage, and maintainer-centric dual metrics across eligible ReviewGrades."""
    ineligible = [g for g in grades if not g.score_eligible]
    needs_adj = [g for g in grades if g.needs_adjudication]
    grades = [g for g in grades if g.score_eligible]
    extras = {
        "ineligible_count": len(ineligible),
        "needs_adjudication_count": len(needs_adj),
        "adjudication_queue": [
            {"task_id": grade.task_id, "reason": grade.adjudication_reason}
            for grade in needs_adj
        ],
    }
    if not grades:
        summary: dict[str, Any] = {
            "count": 0,
            "total_score": 0.0,
            "max_possible_score": 0.0,
            "percentage_score": None if ineligible else 0.0,
            "mean_task_percentage": None if ineligible else 0.0,
            "blocking_total": 0,
            "blocking_caught": 0,
            "blocking_recall": None,
            "blocking_poc_verified": 0,
            "poc_verified_blocking_rate": None,
            "merge_ready_total": 0,
            "merge_ready_false_blocks": 0,
            "false_block_rate": None,
            "anchor_hit_rate": None,
            **extras,
        }
        if poc_details is not None:
            summary["poc_outcomes"] = dict(
                sorted(Counter(classify_poc_outcome(d) for d in poc_details).items())
            )
        return summary

    total_score = round(sum(g.total_score for g in grades), 4)
    max_possible = round(sum(g.max_score for g in grades), 4)
    pct = round(100.0 * total_score / max_possible, 2) if max_possible > 0 else 0.0
    mean_pct = round(sum(g.normalized_score for g in grades) / len(grades), 2)

    blocking = [g for g in grades if g.ground_truth_label != "merge_ready"]
    blocking_caught = sum(1 for g in blocking if g.predicted_decision != "merge_ready")
    blocking_poc_verified = sum(
        1 for g in blocking if g.predicted_decision != "merge_ready" and g.poc_verified
    )
    merge_ready = [g for g in grades if g.ground_truth_label == "merge_ready"]
    merge_ready_false_blocks = sum(1 for g in merge_ready if g.predicted_decision != "merge_ready")

    summary = {
        "count": len(grades),
        "total_score": total_score,
        "max_possible_score": max_possible,
        "percentage_score": pct,
        "mean_task_percentage": mean_pct,
        "blocking_total": len(blocking),
        "blocking_caught": blocking_caught,
        "blocking_recall": (
            round(100.0 * blocking_caught / len(blocking), 2) if blocking else None
        ),
        "blocking_poc_verified": blocking_poc_verified,
        "poc_verified_blocking_rate": (
            round(100.0 * blocking_poc_verified / len(blocking), 2) if blocking else None
        ),
        "merge_ready_total": len(merge_ready),
        "merge_ready_false_blocks": merge_ready_false_blocks,
        "false_block_rate": (
            round(100.0 * merge_ready_false_blocks / len(merge_ready), 2) if merge_ready else None
        ),
        "anchor_hit_rate": (
            round(100.0 * sum(1 for g in blocking if g.anchor_hit) / len(blocking), 2)
            if blocking
            else None
        ),
        **extras,
    }
    if poc_details is not None:
        summary["poc_outcomes"] = dict(
            sorted(Counter(classify_poc_outcome(d) for d in poc_details).items())
        )
    return summary


def summarize_fix_pairs(
    pairs: list[dict[str, str]],
    results_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute before/after-fix pair flip-rate and pair-gated score metrics."""
    ideal = 0
    ideal_with_poc = 0
    persistent_fb = 0
    missed_before = 0
    inverted = 0
    evaluated = 0
    gated_score_sum = 0.0
    gated_max_sum = 0.0
    has_grade_scores = False

    def _decision(tid: str) -> str | None:
        item = results_by_id.get(tid)
        if not item or item.get("status") != "ok":
            return None
        grade = item.get("grade")
        if isinstance(grade, dict) and grade.get("score_eligible") is False:
            return None
        if isinstance(grade, dict) and grade.get("predicted_decision"):
            return str(grade["predicted_decision"])
        verdict = item.get("verdict")
        if isinstance(verdict, dict) and verdict.get("decision"):
            return str(verdict["decision"])
        return None

    def _poc_ok(tid: str) -> bool:
        item = results_by_id.get(tid) or {}
        grade = item.get("grade")
        if isinstance(grade, dict) and "poc_verified" in grade:
            return bool(grade["poc_verified"])
        return bool(item.get("poc_verified"))

    for pair in pairs:
        before_tid = str(pair.get("before_task_id") or "")
        after_tid = str(pair.get("after_task_id") or "")
        before_dec = _decision(before_tid)
        after_dec = _decision(after_tid)
        if before_dec is None or after_dec is None:
            continue
        evaluated += 1
        before_blocked = before_dec != "merge_ready"
        after_clean = after_dec == "merge_ready"
        if before_blocked and after_clean:
            ideal += 1
            if _poc_ok(before_tid):
                ideal_with_poc += 1
        elif before_blocked and not after_clean:
            persistent_fb += 1
        elif not before_blocked and after_clean:
            missed_before += 1
        else:
            inverted += 1

        b_grade = (results_by_id.get(before_tid) or {}).get("grade")
        a_grade = (results_by_id.get(after_tid) or {}).get("grade")
        if isinstance(b_grade, dict) and isinstance(a_grade, dict):
            if "total_score" in b_grade and "max_score" in b_grade and "total_score" in a_grade and "max_score" in a_grade:
                has_grade_scores = True
                b_total = float(b_grade["total_score"])
                a_total = float(a_grade["total_score"])
                # Only award positive before-fix credit when the model truly flips on after-fix.
                effective_b = b_total if (before_blocked and after_clean) else min(0.0, b_total)
                gated_score_sum += effective_b + a_total
                gated_max_sum += float(b_grade["max_score"]) + float(a_grade["max_score"])

    flip_rate = round(100.0 * ideal / evaluated, 2) if evaluated > 0 else None
    poc_flip_rate = round(100.0 * ideal_with_poc / evaluated, 2) if evaluated > 0 else None
    gated_pct = (
        round(100.0 * gated_score_sum / gated_max_sum, 2)
        if has_grade_scores and gated_max_sum > 0
        else None
    )

    return {
        "total_pairs": len(pairs),
        "evaluated_pairs": evaluated,
        "ideal_discrimination": ideal,
        "ideal_with_poc": ideal_with_poc,
        "persistent_false_block": persistent_fb,
        "missed_before_clean_after": missed_before,
        "inverted_pair": inverted,
        "pair_discrimination_rate": flip_rate,
        "pair_flip_rate": flip_rate,
        "pair_poc_flip_rate": poc_flip_rate,
        "pair_gated_score": round(gated_score_sum, 4) if has_grade_scores else None,
        "pair_gated_max_score": round(gated_max_sum, 4) if has_grade_scores else None,
        "pair_gated_percentage_score": gated_pct,
    }


class WSL2GpuRunner:
    """Runs GPU verification commands inside WSL2 on a configurable SSH-accessible GPU host (`STOICEVAL_GPU_SSH_TARGET`)."""

    def __init__(
        self,
        ssh_target: str | None = None,
        wsl_distro: str | None = None,
        remote_venv: str | None = None,
        timeout_sec: int = 300,
    ) -> None:
        self.ssh_target = ssh_target or os.environ.get("STOICEVAL_GPU_SSH_TARGET") or "gpu-host"
        self.wsl_distro = wsl_distro or os.environ.get("STOICEVAL_GPU_WSL_DISTRO") or "Ubuntu-22.04"
        self.remote_venv = remote_venv or os.environ.get("STOICEVAL_GPU_REMOTE_VENV") or "/root/src/sglang/.venv"
        self.timeout_sec = timeout_sec

    def build_ssh_command(self, inner_bash: str) -> list[str]:
        remote_cmd = f"wsl -d {shlex.quote(self.wsl_distro)} -- bash -lc {shlex.quote(inner_bash)}"
        return [
            "ssh",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "BatchMode=yes",
            self.ssh_target,
            remote_cmd,
        ]

    def run_bash(self, inner_bash: str) -> subprocess.CompletedProcess[str]:
        """Execute `inner_bash` inside WSL2 via stdin (`bash -ls`) to avoid Windows OpenSSH quoting issues."""
        return subprocess.run(
            [
                "ssh",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "BatchMode=yes",
                self.ssh_target,
                f"wsl -d {self.wsl_distro} -- bash -ls",
            ],
            input=inner_bash,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_sec,
        )


def _apply_patch_text(repo_dir: Path, patch_text: str) -> None:
    if not patch_text.strip():
        return
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        cwd=repo_dir,
        # A snapshot nested under another checkout must not inherit its Git prefix.
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "GIT_CEILING_DIRECTORIES": str(repo_dir.resolve().parent),
        },
        input=patch_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode == 0:
        return
    git_err = proc.stderr.strip() or proc.stdout.strip()
    raise RuntimeError(f"git apply failed: {git_err}")


_ENV_ERROR_RE = re.compile(
    r"(?:No module named |ModuleNotFoundError:|ImportError: cannot import name |: command not found|env: .*: No such file or directory)"
)
_PR_INVALID_RE = re.compile(
    r"(?:SyntaxError|IndentationError|ERROR collecting|no tests ran|collected 0 items|"
    r"fixture '.+' not found|error: could not compile)"
)
_PYTEST_INVALID_RCS: frozenset[int] = frozenset({2, 3, 4, 5})


def _is_invalid_failure(track: dict[str, Any] | None, cmd: str = "") -> bool:
    """True when the PR-side failure is an import/collection/compile error, not an assertion failure."""
    if not track:
        return False
    if "pytest_result" in track:
        return not track["pytest_result"].get("valid")
    text = f"{track.get('stderr', '')}\n{track.get('stdout', '')}"
    if _PR_INVALID_RE.search(text) or _ENV_ERROR_RE.search(text):
        return True
    rc = track.get("returncode")
    return bool("pytest" in (cmd or "") and rc is not None and int(rc) in _PYTEST_INVALID_RCS)


_REMOTE_SECTION_RE = re.compile(
    r"^---(PR_STDOUT|PR_STDERR|BASE_STDOUT|BASE_STDERR)---\r?$",
    re.MULTILINE,
)


def _dedup_join_paths(entries: list[str], existing: str) -> str:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in [*entries, *(existing.split(os.pathsep) if existing else [])]:
        if raw and raw not in seen:
            seen.add(raw)
            ordered.append(raw)
    return os.pathsep.join(ordered)


def _build_local_poc_env(repo_dir: Path) -> dict[str, str]:
    """Build local CPU PoC subprocess env pinning active venv bin + repo-under-test src."""
    env = os.environ.copy()
    # Do not .resolve() sys.executable so .venv/bin stays ahead of system Python.
    bin_entries = [str(Path(sys.executable).parent)]
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir():
        bin_entries.append(str(cargo_bin))
    env["PATH"] = _dedup_join_paths(bin_entries, env.get("PATH", ""))

    py_entries: list[str] = []
    src_dir = repo_dir / "src"
    if src_dir.is_dir():
        py_entries.append(str(src_dir))
    py_entries.append(str(repo_dir))
    env["PYTHONPATH"] = _dedup_join_paths(py_entries, env.get("PYTHONPATH", ""))
    return env


def _parse_remote_poc_sections(stdout: str) -> dict[str, str]:
    sections = {
        "PR_STDOUT": "",
        "PR_STDERR": "",
        "BASE_STDOUT": "",
        "BASE_STDERR": "",
    }
    matches = list(_REMOTE_SECTION_RE.finditer(stdout or ""))
    for idx, match in enumerate(matches):
        key = match.group(1)
        start = match.end()
        if start < len(stdout) and stdout[start] == "\n":
            start += 1
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stdout)
        sections[key] = stdout[start:end].rstrip("\n")
    return sections


def classify_poc_outcome(poc_detail: dict[str, Any] | None) -> str:
    """Classify a PoC verification result into a specific execution/assertion outcome."""
    if poc_detail is None or poc_detail.get("reason") == "missing poc_patch or poc_test_cmd":
        return "no_poc"
    if poc_detail.get("control_failure"):
        return str(poc_detail["control_failure"])
    if bool(poc_detail.get("verified")):
        return "verified"

    err = str(poc_detail.get("error") or "")
    err_lower = err.lower()
    if "git apply failed" in err_lower:
        return "patch_apply_failed"
    if "timed out" in err_lower:
        return "timeout"
    if err or poc_detail.get("ssh_returncode") not in (None, 0):
        return "env_error"

    pr_track = poc_detail.get("pr_track") or {}
    base_track = poc_detail.get("base_track") or {}
    pr_rc = pr_track.get("returncode")
    base_rc = base_track.get("returncode")
    if pr_rc is None or base_rc is None or int(pr_rc) < 0 or int(base_rc) < 0:
        return "env_error"

    pr_rc_i = int(pr_rc)
    base_rc_i = int(base_rc)
    if base_rc_i != 0:
        base_text = f"{base_track.get('stderr', '')}\n{base_track.get('stdout', '')}"
        if _ENV_ERROR_RE.search(base_text):
            return "env_error"

    if pr_rc_i == 0 and base_rc_i == 0:
        return "both_passed"
    if pr_rc_i == 0 and base_rc_i != 0:
        return "inverted"
    if pr_rc_i != 0 and base_rc_i == 0:
        return "pr_invalid_failure"
    return "both_failed"


def _direct_pytest(command: str) -> bool:
    if re.search(r"[;&|<>\x60\n]|\$\(|--junit(?:xml|-xml)|(?:^|\s)--(?:\s|$)", command):
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    while words and re.match(r"^[A-Za-z_]\w*=", words[0]):
        words.pop(0)
    return bool(
        words
        and (
            Path(words[0]).name == "pytest"
            or (
                re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(words[0]).name)
                and words[1:3] == ["-m", "pytest"]
            )
        )
    )


def _pytest_evidence(report: Path, returncode: int) -> dict[str, Any]:
    """Differentiate outer test failures from expected exception text in captured output."""
    try:
        cases = ET.parse(report).findall(".//testcase")
    except (OSError, ET.ParseError):
        return {"valid": False, "reason": "missing_or_invalid_junit"}
    if not cases or any(
        case.find("error") is not None or case.find("skipped") is not None for case in cases
    ):
        return {"valid": False, "reason": "empty_error_or_skip"}
    ids = sorted((case.get("classname", ""), case.get("name", "")) for case in cases)
    failures = [element for case in cases for element in case.findall("failure")]
    failed_ids = sorted(
        (case.get("classname", ""), case.get("name", ""))
        for case in cases if case.find("failure") is not None
    )
    valid = len(ids) == len(set(ids)) and returncode == int(bool(failures)) and all(
        re.match(r"^(?:assert\b|AssertionError\b|Failed:)", failure.get("message", "").strip())
        for failure in failures
    )
    return {
        "valid": valid,
        "cases": len(ids),
        "case_digest": sha256_json(ids),
        "failures": len(failures),
        "failure_digest": sha256_json(failed_ids),
        "failed_cases": [list(node) for node in failed_ids],
        "failed_assertions": [
            {
                "case": [case.get("classname", ""), case.get("name", "")],
                "lines": [
                    line.lstrip("> ").strip()
                    for failure in case.findall("failure")
                    for line in (failure.text or "").splitlines()
                    if line.startswith(">") and "assert" in line
                ],
            }
            for case in cases if case.find("failure") is not None
        ],
    }


def _same_pytest_cases(detail: dict[str, Any], *, include_fixed: bool) -> bool:
    tracks = ["base_track", "pr_track"]
    if include_fixed:
        tracks.append("fixed_track")
    results = [(detail.get(name) or {}).get("pytest_result") or {} for name in tracks]
    if not any(results):
        return not (
            detail.get("runner") == "local-cpu" and _direct_pytest(detail.get("test_cmd", ""))
        )
    return all(
        row.get("valid")
        and row.get("case_digest")
        and row["case_digest"] == results[0].get("case_digest")
        for row in results
    )


def _run_local_poc_track(
    base_tar: Path,
    pr_patch: str,
    poc_patch: str,
    test_cmd: str,
    *,
    apply_pr: bool,
    timeout_sec: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        repo_dir = Path(tmp) / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(base_tar, "r:gz") as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(repo_dir, filter="data")
            else:
                tf.extractall(repo_dir)
        if apply_pr:
            _apply_patch_text(repo_dir, pr_patch)
        _apply_patch_text(repo_dir, poc_patch)
        report = Path(tmp) / "poc.xml" if _direct_pytest(test_cmd) else None
        command = (
            test_cmd if report is None else f"{test_cmd} --junitxml={shlex.quote(str(report))}"
        )
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=repo_dir,
            env=_build_local_poc_env(repo_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        result = {
            "returncode": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }
        if report is not None:
            result["pytest_result"] = _pytest_evidence(report, proc.returncode)
        return result


def _run_remote_gpu_poc(
    base_tar: Path,
    pr_patch: str,
    poc_patch: str,
    test_cmd: str,
    runner: WSL2GpuRunner,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    remote_dir = f"/tmp/stoiceval-poc-{job_id}"
    tar_b64 = base64.b64encode(base_tar.read_bytes()).decode("ascii")
    pr_b64 = base64.b64encode(pr_patch.encode("utf-8")).decode("ascii")
    poc_b64 = base64.b64encode(poc_patch.encode("utf-8")).decode("ascii")
    cmd_b64 = base64.b64encode(test_cmd.encode("utf-8")).decode("ascii")

    script = f"""set -euo pipefail
JOB_DIR={shlex.quote(remote_dir)}
VENV={shlex.quote(runner.remote_venv)}
mkdir -p "$JOB_DIR/pr" "$JOB_DIR/base"
trap 'rm -rf "$JOB_DIR"' EXIT

base64 -d <<'EOF' > "$JOB_DIR/base.tar.gz"
{tar_b64}
EOF
base64 -d <<'EOF' > "$JOB_DIR/pr.patch"
{pr_b64}
EOF
base64 -d <<'EOF' > "$JOB_DIR/poc.patch"
{poc_b64}
EOF
CMD=$(printf '%s' {shlex.quote(cmd_b64)} | base64 -d)

export PATH="$VENV/bin:$PATH"

tar -xzf "$JOB_DIR/base.tar.gz" -C "$JOB_DIR/pr"
cd "$JOB_DIR/pr"
git apply --whitespace=nowarn "$JOB_DIR/pr.patch"
git apply --whitespace=nowarn "$JOB_DIR/poc.patch"
set +e
bash -lc "$CMD" >"$JOB_DIR/pr.out" 2>"$JOB_DIR/pr.err"
PR_RC=$?
set -e

tar -xzf "$JOB_DIR/base.tar.gz" -C "$JOB_DIR/base"
cd "$JOB_DIR/base"
git apply --whitespace=nowarn "$JOB_DIR/poc.patch"
set +e
bash -lc "$CMD" >"$JOB_DIR/base.out" 2>"$JOB_DIR/base.err"
BASE_RC=$?
set -e

echo "PR_RC=$PR_RC"
echo "BASE_RC=$BASE_RC"
echo "---PR_STDOUT---"
tail -c 2000 "$JOB_DIR/pr.out" || true
echo "---PR_STDERR---"
tail -c 2000 "$JOB_DIR/pr.err" || true
echo "---BASE_STDOUT---"
tail -c 2000 "$JOB_DIR/base.out" || true
echo "---BASE_STDERR---"
tail -c 2000 "$JOB_DIR/base.err" || true
"""
    proc = runner.run_bash(script)
    pr_rc = -1
    base_rc = -1
    for line in proc.stdout.splitlines():
        if line.startswith("PR_RC="):
            pr_rc = int(line.split("=", 1)[1])
        elif line.startswith("BASE_RC="):
            base_rc = int(line.split("=", 1)[1])
    sections = _parse_remote_poc_sections(proc.stdout)
    res: dict[str, Any] = {
        "runner": "wsl2-gpu-4090",
        "ssh_returncode": proc.returncode,
        "pr_track": {
            "returncode": pr_rc,
            "stdout": sections["PR_STDOUT"],
            "stderr": sections["PR_STDERR"],
        },
        "base_track": {
            "returncode": base_rc,
            "stdout": sections["BASE_STDOUT"],
            "stderr": sections["BASE_STDERR"],
        },
        "test_cmd": test_cmd,
        "verified": (
            proc.returncode == 0
            and pr_rc != 0
            and base_rc == 0
            and not _is_invalid_failure({"returncode": pr_rc, **{"stdout": sections["PR_STDOUT"], "stderr": sections["PR_STDERR"]}}, test_cmd)
        ),
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
    }
    res["outcome"] = classify_poc_outcome(res)
    return res


def _check_repair(
    result: dict[str, Any],
    package_dir: Path,
    verdict: ReviewVerdict,
    gt: dict[str, Any],
    timeout_sec: int,
    runner: WSL2GpuRunner | None = None,
) -> dict[str, Any]:
    repair = gt.get("repair")
    if not repair or not result.get("verified"):
        return result
    result.update(behavior_changed=True, verified=False, causal_verified=False)
    fixed = package_dir / "fixed.patch"
    base = package_dir / "blind" / "base.tar.gz"
    if (
        not fixed.is_file()
        or sha256_file(fixed) != repair.get("sha256")
        or repair.get("base_sha") != gt["effective_base_sha"]
        or (
            repair.get("kind") == "same_base_projection_v2"
            and (
                sha256_file(base) != repair.get("base_archive_sha256")
                or sha256_file(package_dir / "blind/pr.patch") != repair.get("proposal_sha256")
            )
        )
    ):
        result["control_failure"] = "control_error"
    else:
        result["fixed_sha256"] = repair["sha256"]
        patch = fixed.read_text(encoding="utf-8")
        cmd = verdict.poc_test_cmd
        if runner is None:
            control = _run_local_poc_track(
                base, patch, verdict.poc_patch, cmd, apply_pr=True, timeout_sec=timeout_sec
            )
        else:
            replay = _run_remote_gpu_poc(base, patch, verdict.poc_patch, cmd, runner)
            if replay["ssh_returncode"] or replay["base_track"]["returncode"] != 0:
                raise RuntimeError("Inconsistent remote control")
            control = replay["pr_track"]
        result["fixed_track"] = control
        track = result["pr_track"]
        output = f"{track.get('stdout', '')}\n{track.get('stderr', '')}"
        assertion = re.search(
            r"AssertionError|\b[1-9]\d* failed\b|\bassertion failed\b", output, re.I
        )
        controls = (result["base_track"], control)
        structured = track.get("pytest_result")
        if structured:
            assertion = structured.get("valid") and structured.get("failures")
        skipped = not structured and any(
            re.search(r"\b[1-9]\d* skipped\b|no tests ran", item.get("stdout", ""))
            for item in controls
        )
        if not _same_pytest_cases(result, include_fixed=True):
            result["control_failure"] = "control_error"
        elif skipped or control["returncode"] not in (0, 1) or _is_invalid_failure(control, cmd):
            result["control_failure"] = "control_error"
        elif (
            track["returncode"] != 1
            or not assertion
            or (not structured and re.search(r"\b[1-9]\d* errors?\b", output))
        ):
            result["control_failure"] = "pr_invalid_failure"
        elif control["returncode"]:
            same_failure = (
                structured.get("failure_digest") == control["pytest_result"].get("failure_digest")
                if structured else bool(re.search(
                    r"\bAssertionError\b|\bassertion failed\b",
                    f"{control.get('stdout', '')}\n{control.get('stderr', '')}", re.I,
                ))
            )
            result["control_failure"] = "persists_after_fix" if same_failure else "control_error"
            result["witness_binding"] = _witness_binding(gt, verdict)
        else:
            result.update(
                verified=True, causal_verified=True, witness_binding=_witness_binding(gt, verdict)
            )
    result["outcome"] = classify_poc_outcome(result)
    return result


def verify_review_poc(
    package_dir: Path,
    verdict: ReviewVerdict,
    ground_truth: dict[str, Any],
    *,
    gpu_runner: WSL2GpuRunner | None = None,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Verify an executable PoC: must FAIL on `base + pr.patch + poc_patch` and PASS on `base + poc_patch`."""
    if not verdict.poc_patch.strip() or not verdict.poc_test_cmd.strip():
        res: dict[str, Any] = {"verified": False, "reason": "missing poc_patch or poc_test_cmd"}
        res["outcome"] = classify_poc_outcome(res)
        return res

    blind_dir = package_dir / "blind"
    base_tar = blind_dir / "base.tar.gz"
    pr_patch = (blind_dir / "pr.patch").read_text(encoding="utf-8", errors="replace")
    hardware = str(ground_truth.get("hardware") or "cpu")

    if hardware == "gpu-4090":
        runner = gpu_runner or WSL2GpuRunner()
        try:
            res = _run_remote_gpu_poc(
                base_tar,
                pr_patch,
                verdict.poc_patch,
                verdict.poc_test_cmd,
                runner,
            )
            res.setdefault("outcome", classify_poc_outcome(res))
            return _check_repair(res, package_dir, verdict, ground_truth, timeout_sec, runner)
        except (RuntimeError, subprocess.TimeoutExpired, OSError, UnicodeError) as exc:
            err_res: dict[str, Any] = {"runner": "wsl2-gpu-4090", "verified": False, "error": str(exc)}
            err_res["outcome"] = classify_poc_outcome(err_res)
            return err_res

    try:
        pr_res = _run_local_poc_track(
            base_tar,
            pr_patch,
            verdict.poc_patch,
            verdict.poc_test_cmd,
            apply_pr=True,
            timeout_sec=timeout_sec,
        )
        base_res = _run_local_poc_track(
            base_tar,
            pr_patch,
            verdict.poc_patch,
            verdict.poc_test_cmd,
            apply_pr=False,
            timeout_sec=timeout_sec,
        )
    except (RuntimeError, subprocess.TimeoutExpired, OSError, UnicodeError) as exc:
        err_res = {"runner": "local-cpu", "verified": False, "error": str(exc)}
        err_res["outcome"] = classify_poc_outcome(err_res)
        return err_res
    local_res: dict[str, Any] = {
        "runner": "local-cpu",
        "pr_track": pr_res,
        "base_track": base_res,
        "test_cmd": verdict.poc_test_cmd,
        "verified": (
            pr_res["returncode"] != 0
            and base_res["returncode"] == 0
            and not _is_invalid_failure(pr_res, verdict.poc_test_cmd)
        ),
    }
    if local_res["verified"] and not _same_pytest_cases(local_res, include_fixed=False):
        local_res.update(verified=False, control_failure="control_error")
    local_res["outcome"] = classify_poc_outcome(local_res)
    try:
        return _check_repair(local_res, package_dir, verdict, ground_truth, timeout_sec)
    except (RuntimeError, subprocess.TimeoutExpired, OSError, UnicodeError) as exc:
        return {**local_res, "verified": False, "control_failure": "control_error",
                "outcome": "control_error", "error": str(exc)}
