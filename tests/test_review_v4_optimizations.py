"""Tests for the Track 2 v4 optimizations:
1. Technical-only filtering & non-technical closure detection
2. PoC-first (v4) scoring & poc_verified_blocking_rate
3. Mandatory after-fix pair packaging, flip-rate & pair-gated scoring
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from stoiceval_live.engine.review_pipeline import (
    pack_review_candidates,
    reverify_review_report,
    run_codex_review_eval,
)
from stoiceval_live.runtime.review_grader import (
    ReviewIssue,
    ReviewVerdict,
    grade_review_verdict,
    summarize_fix_pairs,
    summarize_review_grades,
)
from stoiceval_live.select.anchor_severity import (
    assign_label_tier,
    classify_anchor_severity,
    classify_non_technical_reason,
    is_technical_defect,
)
from stoiceval_live.select.review_miner import (
    NON_TECH_CLOSE_RE,
    ReviewAnchor,
    ReviewSnapshotCandidate,
    classify_pr_candidates,
)
from stoiceval_live.utils import atomic_write_json


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init")
    _git(path, "config", "user.email", "dev@example.com")
    _git(path, "config", "user.name", "Dev")
    return path


def _commit(repo: Path, msg: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _pr(
    number: int,
    *,
    state: str = "MERGED",
    head: str = "b" * 40,
    reviews: list[dict] | None = None,
    threads: list[dict] | None = None,
) -> dict:
    return {
        "number": number,
        "title": "Update parser behavior",
        "body": "Details",
        "url": f"https://github.com/org/repo/pull/{number}",
        "state": state,
        "isDraft": False,
        "createdAt": "2026-01-01T00:00:00Z",
        "updatedAt": "2026-01-02T00:00:00Z",
        "lastEditedAt": None,
        "mergedAt": "2026-01-02T00:00:00Z" if state == "MERGED" else None,
        "closedAt": "2026-01-02T00:00:00Z" if state == "CLOSED" else None,
        "baseRefOid": "a" * 40,
        "headRefOid": head,
        "additions": 20,
        "deletions": 10,
        "changedFiles": 1,
        "author": {"login": "contrib"},
        "labels": {"nodes": []},
        "files": {"nodes": [{"path": "src/core.py"}]},
        "commits": {
            "nodes": [
                {
                    "commit": {
                        "oid": head,
                        "committedDate": "2026-01-02T00:00:00Z",
                        "statusCheckRollup": {"state": "SUCCESS"},
                    }
                }
            ]
        },
        "reviews": {"nodes": reviews or []},
        "reviewThreads": {"nodes": threads or []},
    }


def _review(state: str, oid: str, body: str = "") -> dict:
    return {
        "author": {"login": "maint"},
        "authorAssociation": "MEMBER",
        "state": state,
        "body": body,
        "submittedAt": "2026-01-01T12:00:00Z",
        "commit": {"oid": oid},
    }


def _thread(body: str, *, commit: str) -> dict:
    return {
        "path": "src/core.py",
        "line": 10,
        "originalLine": 10,
        "diffSide": "RIGHT",
        "isResolved": True,
        "isOutdated": False,
        "comments": {
            "nodes": [
                {
                    "author": {"login": "maint"},
                    "authorAssociation": "MEMBER",
                    "body": body,
                    "createdAt": "2026-01-01T12:00:00Z",
                    "originalCommit": {"oid": commit},
                }
            ]
        },
    }


# --------------------------------------------------------------------------- 1. Technical-only filtering
def test_non_technical_reason_and_technical_only_tier() -> None:
    assert classify_non_technical_reason("Closing as duplicate of #123") == "duplicate_or_stale"
    assert classify_non_technical_reason("This is not on our roadmap and we don't want to support it") == "roadmap_or_policy"
    assert classify_non_technical_reason("This causes a race condition and memory leak") is None
    assert classify_anchor_severity("This introduces a SQL injection vulnerability") == "defect"
    assert classify_anchor_severity("Closing as not planned for our roadmap") == "policy"

    # technical_only requires at least one defect anchor
    assert assign_label_tier("request_changes", ["preference", "question"], technical_only=True) == "drop"
    assert assign_label_tier("request_changes", ["preference", "defect"], technical_only=True) == "needs_gate"
    assert assign_label_tier("reject", ["unknown"], technical_only=True) == "drop"
    assert assign_label_tier("reject", ["defect"], technical_only=True) == "needs_gate"


def test_miner_technical_only_drops_non_defect_rc_and_roadmap_rejects() -> None:
    early = "c" * 40
    pref_rc = _pr(
        101,
        reviews=[_review("CHANGES_REQUESTED", early)],
        threads=[_thread("I'd prefer renaming this helper to be cleaner", commit=early)],
    )
    defect_rc = _pr(
        102,
        reviews=[_review("CHANGES_REQUESTED", early)],
        threads=[_thread("This causes an off-by-one bug and corrupts the buffer", commit=early)],
    )
    roadmap_reject = _pr(
        103,
        state="CLOSED",
        reviews=[
            _review(
                "COMMENTED",
                "b" * 40,
                body="Thanks for the PR, but this feature is not on our roadmap and we have no plans to support it.",
            )
        ],
    )
    dropped: list[dict] = []
    cands, stats = classify_pr_candidates(
        "org/repo",
        [pref_rc, defect_rc, roadmap_reject],
        dropped=dropped,
        technical_only=True,
    )
    assert [c.pr_number for c in cands] == [102]
    # PR 101: no technical defect anchor; PR 103: roadmap-only closure (now recorded, not silent)
    assert stats["filtered_non_technical"] == 2
    assert any(d["pr_number"] == 101 and d["reason"] == "non_technical_only:request_changes" for d in dropped)
    assert any(
        d["pr_number"] == 103 and d["reason"] == "non_technical_close:roadmap_or_policy" for d in dropped
    )


def test_technical_only_rejects_weak_defect_words_in_policy_prose() -> None:
    # Weak defect words (`None`, `cannot`, `drops`) must not rescue roadmap / scope closures.
    assert is_technical_defect("None of us want this; it's not on our roadmap.") is False
    assert is_technical_defect("We cannot accept this, it is out of scope for the project.") is False
    assert classify_non_technical_reason("None of us want this; it's not on our roadmap.") == "roadmap_or_policy"
    # Strong defect terms win even alongside policy wording; weak terms count without it.
    assert is_technical_defect("Out of scope for this PR, but this also introduces a race on the lock.")
    assert is_technical_defect("This returns None when the key is missing and the caller crashes later.")
    assert is_technical_defect("This drops the last element of the batch.")
    assert is_technical_defect("nit: maybe a race here?") is False

    early = "c" * 40
    policy_rc = _pr(
        104,
        reviews=[_review("CHANGES_REQUESTED", early)],
        threads=[_thread("None of us want this behavior; it is not on our roadmap.", commit=early)],
    )
    stale_bug_reject = _pr(
        105,
        state="CLOSED",
        reviews=[
            _review(
                "COMMENTED",
                "b" * 40,
                body="This reads a stale cache entry under concurrent writers and returns the wrong result.",
            )
        ],
    )
    dropped: list[dict] = []
    cands, stats = classify_pr_candidates(
        "org/repo", [policy_rc, stale_bug_reject], dropped=dropped, technical_only=True
    )
    assert [c.pr_number for c in cands] == [105]
    assert stats["filtered_non_technical"] == 1


def test_default_mining_keeps_legacy_non_tech_close_filter() -> None:
    # Without --technical-only, the legacy closure regex is unchanged: roadmap wording does not
    # suppress a substantive review, so v2/v3 mining output stays reproducible.
    roadmap_reject = _pr(
        106,
        state="CLOSED",
        reviews=[
            _review(
                "COMMENTED",
                "b" * 40,
                body="Thanks for the PR, but this feature is not on our roadmap and we have no plans to support it.",
            )
        ],
    )
    dropped: list[dict] = []
    cands, stats = classify_pr_candidates("org/repo", [roadmap_reject], dropped=dropped)
    assert stats["filtered_non_technical"] == 0
    assert stats["reject"] + stats["filtered_trivial_label"] == 1
    assert not NON_TECH_CLOSE_RE.search("not on our roadmap")


# --------------------------------------------------------------------------- 2. PoC-first v4 scoring
def test_v4_scoring_rewards_verified_poc_and_caps_text_only_blocks() -> None:
    gt_rc = {
        "task_id": "rc-1",
        "label": "request_changes",
        "anchors": [{"path": "src/core.py", "line": 10, "summary": "race condition", "blocking": True}],
    }
    anchored_block = ReviewVerdict(
        decision="request_changes",
        issues=[ReviewIssue(path="src/core.py", line=10, summary="race condition")],
    )
    unanchored_block = ReviewVerdict(
        decision="request_changes",
        issues=[ReviewIssue(path="src/other.py", line=1, summary="guess")],
    )

    # With verified PoC + anchor hit -> 100%
    g_poc = grade_review_verdict(anchored_block, gt_rc, poc_verified=True, scoring_version="v4")
    assert g_poc.scoring_version == "v4"
    assert g_poc.poc_bonus == 1.0
    assert g_poc.normalized_score == 100.0

    # Without verified PoC even with exact anchor hit -> capped at 0.4 / 1.5 = 26.67%
    g_text = grade_review_verdict(anchored_block, gt_rc, poc_verified=False, scoring_version="v4")
    assert g_text.poc_bonus == 0.0
    assert g_text.total_score == 0.4
    assert g_text.normalized_score == 26.67

    # Without verified PoC and without anchor hit -> 0%
    g_guess = grade_review_verdict(unanchored_block, gt_rc, poc_verified=False, scoring_version="v4")
    assert g_guess.total_score == 0.0
    assert g_guess.normalized_score == 0.0

    # merge_ready false block without PoC gets steeper -0.75 penalty in v4
    gt_mr = {"task_id": "mr-1", "label": "merge_ready", "anchors": []}
    g_fp = grade_review_verdict(anchored_block, gt_mr, poc_verified=False, scoring_version="v4")
    assert g_fp.false_positive_penalty == 0.75
    assert g_fp.total_score == -0.75

    # Summary reports poc_verified_blocking_rate
    summary = summarize_review_grades([g_poc, g_text, g_fp])
    assert summary["blocking_total"] == 2
    assert summary["blocking_poc_verified"] == 1
    assert summary["poc_verified_blocking_rate"] == 50.0

    # Text-only block on the right file but outside the anchor window -> no localization credit
    near_miss = ReviewVerdict(
        decision="request_changes",
        issues=[ReviewIssue(path="src/core.py", line=25, summary="race condition")],
    )
    g_near = grade_review_verdict(near_miss, gt_rc, poc_verified=False, scoring_version="v4")
    assert g_near.anchor_hit is False
    assert g_near.total_score == 0.0


def test_v4_verified_poc_requires_anchor_relevance_and_no_free_quarantine() -> None:
    gt_rc = {
        "task_id": "rc-2",
        "label": "request_changes",
        "anchors": [{"path": "src/core.py", "line": 10, "summary": "race condition", "blocking": True}],
    }
    off_target = ReviewVerdict(
        decision="request_changes",
        issues=[ReviewIssue(path="src/other.py", line=1, summary="behavior changed")],
    )
    # A verified PoC only proves a behavior difference; off-target PoCs get partial credit only.
    g = grade_review_verdict(off_target, gt_rc, poc_verified=True, scoring_version="v4")
    assert g.poc_bonus == 0.25
    assert g.total_score == 0.45
    assert g.extra_verified_finding is True
    assert g.needs_adjudication is True
    assert g.score_eligible is True

    # No localizable anchors (e.g. reverted PR without review threads): full credit, but audited.
    gt_rev = {"task_id": "rev-1", "label": "reverted", "anchors": []}
    g_rev = grade_review_verdict(off_target, gt_rev, poc_verified=True, scoring_version="v4")
    assert g_rev.poc_bonus == 1.5
    assert g_rev.max_score == 1.8
    assert g_rev.needs_adjudication is True

    # merge_ready blocked WITH a verified PoC: penalty still applies (adjudication may overturn).
    gt_mr = {"task_id": "mr-2", "label": "merge_ready", "anchors": []}
    g_mr = grade_review_verdict(off_target, gt_mr, poc_verified=True, scoring_version="v4")
    assert g_mr.score_eligible is True
    assert g_mr.needs_adjudication is True
    assert g_mr.false_positive_penalty == 0.75
    assert g_mr.total_score == -0.75
    summary = summarize_review_grades([g_mr])
    assert summary["merge_ready_false_blocks"] == 1
    assert summary["needs_adjudication_count"] == 1

    # "Always block + behavior-diff PoC" must not dominate: compare against an honest reviewer.
    gamer = [g, g_mr]
    honest = [
        grade_review_verdict(
            ReviewVerdict(
                decision="request_changes",
                issues=[ReviewIssue(path="src/core.py", line=10, summary="race")],
            ),
            gt_rc,
            poc_verified=True,
            scoring_version="v4",
        ),
        grade_review_verdict(ReviewVerdict(decision="merge_ready"), gt_mr, scoring_version="v4"),
    ]
    assert (
        summarize_review_grades(gamer)["percentage_score"]
        < 0
        < summarize_review_grades(honest)["percentage_score"]
    )


# --------------------------------------------------------------------------- 3. Pair flip-rate & pair-gated scoring
def test_summarize_fix_pairs_penalizes_persistent_false_block_and_tracks_poc_flip() -> None:
    pairs = [
        {"before_task_id": "p1-before", "after_task_id": "p1-after"},
        {"before_task_id": "p2-before", "after_task_id": "p2-after"},
    ]
    results_by_id = {
        # Pair 1: ideal flip with verified PoC
        "p1-before": {
            "status": "ok",
            "poc_verified": True,
            "grade": {
                "predicted_decision": "request_changes",
                "poc_verified": True,
                "total_score": 1.5,
                "max_score": 1.5,
            },
        },
        "p1-after": {
            "status": "ok",
            "poc_verified": False,
            "grade": {
                "predicted_decision": "merge_ready",
                "poc_verified": False,
                "total_score": 1.0,
                "max_score": 1.0,
            },
        },
        # Pair 2: conservative model blocks both before and after -> before credit zeroed out!
        "p2-before": {
            "status": "ok",
            "poc_verified": False,
            "grade": {
                "predicted_decision": "request_changes",
                "poc_verified": False,
                "total_score": 0.4,
                "max_score": 1.5,
            },
        },
        "p2-after": {
            "status": "ok",
            "poc_verified": False,
            "grade": {
                "predicted_decision": "request_changes",
                "poc_verified": False,
                "total_score": -0.75,
                "max_score": 1.0,
            },
        },
    }
    ps = summarize_fix_pairs(pairs, results_by_id)
    assert ps["evaluated_pairs"] == 2
    assert ps["ideal_discrimination"] == 1
    assert ps["ideal_with_poc"] == 1
    assert ps["persistent_false_block"] == 1
    assert ps["pair_flip_rate"] == 50.0
    assert ps["pair_poc_flip_rate"] == 50.0
    # Pair 1 contributes 1.5 + 1.0 = 2.5; Pair 2 contributes 0.0 (before zeroed) + (-0.75) = -0.75 -> 1.75 / 5.0 = 35.0%
    assert ps["pair_gated_score"] == 1.75
    assert ps["pair_gated_max_score"] == 5.0
    assert ps["pair_gated_percentage_score"] == 35.0


def test_pack_with_after_fix_and_require_pairs_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path / "src_repo")
    (repo / "src").mkdir()
    (repo / "src" / "core.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    base = _commit(repo, "base")
    (repo / "src" / "core.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    rc = _commit(repo, "rc")
    (repo / "src" / "core.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    final = _commit(repo, "final")

    cand = ReviewSnapshotCandidate(
        repo="acme/calc",
        pr_number=7,
        label="request_changes",
        base_sha=base,
        head_sha=rc,
        final_head_sha=final,
        snapshot_ts="2026-01-01T12:00:00Z",
        title="Fix core",
        body="Details",
        changed_files=["src/core.py"],
        anchors=[ReviewAnchor(path="src/core.py", line=2, summary="wrong return value", severity="defect")],
    )

    monkeypatch.setattr("stoiceval_live.engine.review_pipeline.ensure_bare_repo", lambda *_a, **_k: repo)
    monkeypatch.setattr("stoiceval_live.engine.review_pipeline.fetch_pr_commits", lambda *_a, **_k: None)

    out_dir = tmp_path / "pkgs"
    manifest = pack_review_candidates(
        [cand],
        out_dir=out_dir,
        repos_cache_dir=tmp_path / "cache",
        include_after_fix=True,
    )
    assert manifest["succeeded"] == 2
    assert len(manifest["pairs"]) == 1
    pair = manifest["pairs"][0]

    # Reverify computes v4 scores + pair_summary automatically
    raw_report = {
        "tasks": [
            {
                "task_id": pair["before_task_id"],
                "status": "ok",
                "verdict": {
                    "decision": "request_changes",
                    "confidence": 0.9,
                    "issues": [{"path": "src/core.py", "line": 2, "category": "correctness", "summary": "wrong"}],
                    "poc_patch": "",
                    "poc_test_cmd": "",
                },
            },
            {
                "task_id": pair["after_task_id"],
                "status": "ok",
                "verdict": {
                    "decision": "merge_ready",
                    "confidence": 0.9,
                    "issues": [],
                    "poc_patch": "",
                    "poc_test_cmd": "",
                },
            },
        ]
    }
    rep_path = tmp_path / "raw_report.json"
    atomic_write_json(rep_path, raw_report)
    reverified = reverify_review_report(out_dir, rep_path, scoring_version="v4")
    assert reverified["scoring_version"] == "v4"
    assert reverified["pair_summary"]["pair_flip_rate"] == 100.0

    # Without pairs in manifest, require_pairs=True fails fast
    no_pair_dir = tmp_path / "no_pairs"
    no_pair_dir.mkdir()
    atomic_write_json(no_pair_dir / "manifest.json", {"tasks": []})
    with pytest.raises(ValueError, match="require-pairs"):
        run_codex_review_eval(no_pair_dir, model="m", api_base="http://x", require_pairs=True)
