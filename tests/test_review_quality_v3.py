"""Tests for the v3 review-track quality changes (anchors, labels, grader, gates, memory, probe)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from stoiceval_live.adapters.llm import TurnResult
from stoiceval_live.engine.review_pipeline import candidate_from_dict, verify_blind_package
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.review_packager import (
    _anchors_support_fix_pair,
    build_after_fix_counterpart,
    build_review_package,
    compute_anchor_resolution,
    strip_pr_boilerplate,
)
from stoiceval_live.runtime.review_grader import (
    ReviewGrade,
    ReviewIssue,
    ReviewVerdict,
    _is_invalid_failure,
    classify_poc_outcome,
    grade_review_verdict,
    summarize_review_grades,
)
from stoiceval_live.runtime.review_smoke import smoke_review_package, touched_test_files
from stoiceval_live.select.anchor_severity import assign_label_tier, classify_anchor_severity
from stoiceval_live.select.review_miner import (
    ReviewAnchor,
    ReviewSnapshotCandidate,
    classify_pr_candidates,
)
from stoiceval_live.supervision.review_gates import (
    arbitrate_review_trials,
    supervise_review_package,
)
from stoiceval_live.supervision.review_probe import probe_latent_defects
from stoiceval_live.utils import atomic_write_json


# --------------------------------------------------------------------------- helpers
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
    merged_at: str = "2026-01-02T00:00:00Z",
    title: str = "Fix edge case in scheduler",
    body: str = "Details",
    reviews: list[dict] | None = None,
    threads: list[dict] | None = None,
    ci: str = "SUCCESS",
) -> dict:
    return {
        "number": number,
        "title": title,
        "body": body,
        "url": f"https://github.com/org/repo/pull/{number}",
        "state": state,
        "isDraft": False,
        "createdAt": "2026-01-01T00:00:00Z",
        "updatedAt": "2026-01-02T00:00:00Z",
        "lastEditedAt": None,
        "mergedAt": merged_at if state == "MERGED" else None,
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
                {"commit": {"oid": head, "committedDate": "2026-01-02T00:00:00Z", "statusCheckRollup": {"state": ci}}}
            ]
        },
        "reviews": {"nodes": reviews or []},
        "reviewThreads": {"nodes": threads or []},
    }


def _review(state: str, oid: str, assoc: str = "MEMBER") -> dict:
    return {
        "author": {"login": "maint"},
        "authorAssociation": assoc,
        "state": state,
        "body": "",
        "submittedAt": "2026-01-01T12:00:00Z",
        "commit": {"oid": oid},
    }


def _thread(body: str, *, commit: str | None = None, line: int | None = 10, original_line: int | None = None,
            side: str = "RIGHT", reply: str | None = None) -> dict:
    comments = [
        {
            "author": {"login": "maint"},
            "authorAssociation": "MEMBER",
            "body": body,
            "createdAt": "2026-01-01T12:00:00Z",
            "originalCommit": {"oid": commit} if commit else None,
        }
    ]
    if reply:
        comments.append(
            {"author": {"login": "contrib"}, "authorAssociation": "CONTRIBUTOR", "body": reply,
             "createdAt": "2026-01-01T13:00:00Z", "originalCommit": None}
        )
    return {
        "path": "src/core.py",
        "line": line,
        "originalLine": original_line,
        "diffSide": side,
        "isResolved": True,
        "isOutdated": False,
        "comments": {"nodes": comments},
    }


class _LLM:
    """Schema-dispatching fake LLM."""

    def __init__(self, label_blocking: bool, responses: list[dict] | None = None) -> None:
        self.label_blocking = label_blocking
        self.responses = list(responses or [])
        self.label_calls = 0
        self.other_calls = 0

    def structured_turn(self, *, prompt, instructions, output_schema, model, effort="high", timeout_sec=240):
        if "anchor_assessments" in (output_schema.get("required") or []):
            self.label_calls += 1
            n = len(json.loads(prompt).get("anchors") or [])
            return TurnResult(
                data={
                    "anchor_assessments": [
                        {"index": i, "blocking": self.label_blocking,
                         "category": "defect" if self.label_blocking else "nit", "rationale": "r"}
                        for i in range(n)
                    ],
                    "label_supported": self.label_blocking,
                    "summary": "s",
                },
                usage={"total_tokens": 1},
                metadata={"provider": "mock"},
            )
        self.other_calls += 1
        return TurnResult(data=self.responses.pop(0), usage={"total_tokens": 1}, metadata={"provider": "mock"})


def _make_pkg(tmp_path: Path, name: str, *, label: str = "request_changes", anchors: list[ReviewAnchor] | None = None,
              pr_number: int = 1) -> Path:
    repo = _init_repo(tmp_path / f"repo_{name}")
    (repo / "src").mkdir()
    (repo / "src" / "core.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    base = _commit(repo, "base")
    (repo / "src" / "core.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    head = _commit(repo, "pr")
    cand = ReviewSnapshotCandidate(
        repo="acme/calc",
        pr_number=pr_number,
        label=label,
        base_sha=base,
        head_sha=head,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="Fix core",
        body="Updates core",
        changed_files=["src/core.py"],
        anchors=anchors if anchors is not None else [ReviewAnchor(path="src/core.py", line=2, summary="wrong return value")],
    )
    return build_review_package(cand, repo, tmp_path / f"pkg_{name}")


# --------------------------------------------------------------------------- severity
@pytest.mark.parametrize(
    "text,expected",
    [
        ("```suggestion\n    os.chmod(str(adir), stat.S_IRUSR | stat.S_IWUSR)\n```", "nit"),
        ("[by Claude Code] **Severity: style | Confidence: High**\n\n**Issue**\n`pack_shard_topk` adds a dispatch", "nit"),
        ("This is not backward compatible when passing nodeid. Previously would have nodeid autouse visibility.", "defect"),
        ("Hmm isn't chmoding parent kinda dangerous? Say I do `rm_rf('/tmp/foo/')`, now it might chmod `/tmp`?", "defect"),
        ("We should also add this as an mdtest with diagnostic assertions. Assert that this call is `# ok`.", "test_coverage"),
        ("Hmm. I have very mixed feelings about using `is_frozen` in more places. That just feels like a slippery slope.", "policy"),
        ("I'd prefer to change `use_def_map` to take a `db` + `scope` argument.", "preference"),
        ("it's not totally clear to me why lambdas need special casing here? Why does this already work correctly?\n```py\nclass Queue:\n    __slots_", "question"),
        ("Handle None here", "defect"),
        ("No need to change, but I prefer dedent for multi-line strings.", "nit"),
        ("", "unknown"),
    ],
)
def test_classify_anchor_severity(text: str, expected: str) -> None:
    assert classify_anchor_severity(text) == expected


def test_assign_label_tier() -> None:
    assert assign_label_tier("request_changes", ["nit", "test_coverage"]) == "drop"
    assert assign_label_tier("request_changes", ["nit", "question"]) == "needs_gate"
    assert assign_label_tier("request_changes", ["preference"]) == "needs_gate"
    assert assign_label_tier("reject", ["policy", "preference"]) == "drop"
    assert assign_label_tier("reject", ["defect"]) == "needs_gate"
    assert assign_label_tier("request_changes", []) == "needs_gate"


# --------------------------------------------------------------------------- miner
def test_miner_commented_fallback_label_rule_and_severity() -> None:
    early = "c" * 40
    pr = _pr(
        10,
        reviews=[_review("COMMENTED", early)],
        threads=[_thread("This breaks backward compatibility for callers", commit=early)],
    )
    cands, stats = classify_pr_candidates("org/repo", [pr])
    assert [c.label for c in cands] == ["request_changes"]
    assert cands[0].label_rule == "commented_fallback"
    assert cands[0].anchors[0].severity == "defect"
    assert stats["request_changes"] == 1


def test_miner_snapshot_commit_filtering_original_line_and_replies() -> None:
    c1, c2 = "1" * 40, "2" * 40
    pr = _pr(
        11,
        reviews=[_review("COMMENTED", c1), _review("CHANGES_REQUESTED", c2)],
        threads=[
            _thread("Old nit about naming", commit=c1, line=3),
            _thread("This can crash on empty input", commit=c2, line=None, original_line=17, reply="fixed in latest"),
            _thread("Removed-side note: leak here", commit=c2, line=5, original_line=5, side="LEFT"),
        ],
    )
    cands, _ = classify_pr_candidates("org/repo", [pr])
    cand = cands[0]
    assert cand.head_sha == c2
    assert cand.label_rule == "changes_requested_state"
    assert [a.comment_commit for a in cand.anchors] == [c2, c2]
    assert cand.anchors[0].line == 17  # originalLine used when line is gone
    assert cand.anchors[0].author_reply == "fixed in latest"
    assert cand.anchors[1].line is None  # LEFT side comments carry no usable line
    assert [a.comment_commit for a in cand.context_anchors] == [c1]


def test_miner_drops_trivial_labels_and_records_reason() -> None:
    early = "d" * 40
    nit_pr = _pr(
        20,
        reviews=[_review("CHANGES_REQUESTED", early)],
        threads=[_thread("nit: rename this variable", commit=early)],
    )
    dropped: list[dict] = []
    cands, stats = classify_pr_candidates("org/repo", [nit_pr], dropped=dropped)
    assert cands == []
    assert stats["filtered_trivial_label"] == 1
    assert dropped[0]["reason"] == "trivial_label:request_changes"

    policy_close = _pr(
        21,
        state="CLOSED",
        reviews=[_review("COMMENTED", "e" * 40)],
        threads=[_thread("Changelog is not maintained by core, out of scope", commit="e" * 40)],
    )
    cands, stats = classify_pr_candidates("org/repo", [policy_close])
    assert cands == []
    assert stats["filtered_trivial_label"] == 1


def test_miner_followup_fix_excludes_merge_ready() -> None:
    head = "f" * 40
    target = _pr(30, head=head, merged_at="2026-01-02T00:00:00Z",
                 reviews=[_review("APPROVED", head)])
    follow = _pr(31, head="9" * 40, merged_at="2026-01-05T00:00:00Z",
                 title="Fix regression introduced in #30", reviews=[])
    cands, stats = classify_pr_candidates("org/repo", [target, follow])
    assert [c.pr_number for c in cands] == []
    assert stats["followup_fixed"] == 1


def test_candidate_roundtrip_with_new_fields() -> None:
    cand = ReviewSnapshotCandidate(
        repo="o/r", pr_number=1, label="request_changes", base_sha="a", head_sha="b", snapshot_ts="t",
        title="x", body="y", changed_files=["f"],
        anchors=[ReviewAnchor(path="f", line=1, summary="s", severity="defect", comment_commit="b", blocking=True)],
        context_anchors=[ReviewAnchor(path="g", line=None, summary="c")],
        label_rule="changes_requested_state",
    )
    data = json.loads(json.dumps(cand.to_dict()))
    data["anchors"][0]["unknown_future_key"] = 1
    back = candidate_from_dict(data)
    assert back.anchors[0].severity == "defect" and back.anchors[0].blocking is True
    assert back.context_anchors[0].path == "g"
    assert back.label_rule == "changes_requested_state"


# --------------------------------------------------------------------------- packager
def test_compute_anchor_resolution(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "r")
    (repo / "a.py").write_text("".join(f"line{i}\n" for i in range(1, 31)), encoding="utf-8")
    (repo / "b.py").write_text("x = 1\n", encoding="utf-8")
    rc = _commit(repo, "rc")
    text = (repo / "a.py").read_text(encoding="utf-8").replace("line5\n", "CHANGED5\n")
    (repo / "a.py").write_text(text, encoding="utf-8")
    final = _commit(repo, "final")
    res = compute_anchor_resolution(
        repo, rc, final,
        [{"path": "a.py", "line": 5}, {"path": "a.py", "line": 28}, {"path": "b.py", "line": 1}, {"path": "a.py", "line": None}],
    )
    assert res == [True, False, False, True]
    assert compute_anchor_resolution(repo, rc, rc, [{"path": "a.py", "line": 5}]) == [None]


def test_build_package_writes_post_review_patch_outside_blind_and_resolution(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "r")
    (repo / "src").mkdir()
    (repo / "src" / "core.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    base = _commit(repo, "base")
    (repo / "src" / "core.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    rc = _commit(repo, "rc")
    (repo / "src" / "core.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    final = _commit(repo, "final")
    cand = ReviewSnapshotCandidate(
        repo="acme/calc", pr_number=7, label="request_changes", base_sha=base, head_sha=rc,
        final_head_sha=final, snapshot_ts="t", title="T", body="B", changed_files=["src/core.py"],
        anchors=[ReviewAnchor(path="src/core.py", line=2, summary="wrong")],
    )
    pkg = build_review_package(cand, repo, tmp_path / "pkg")
    assert (pkg / "post_review.patch").is_file()
    assert not (pkg / "blind" / "post_review.patch").exists()
    gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))
    assert gt["anchors"][0]["addressed_by_code"] is True
    assert verify_blind_package(pkg) == []
    (pkg / "blind" / "post_review.patch").write_text("leak", encoding="utf-8")
    assert any("post_review.patch" in e for e in verify_blind_package(pkg))
    # after-fix counterpart is allowed because the anchor was addressed by code
    assert build_after_fix_counterpart(pkg, repo, tmp_path / "after") is not None


def test_fix_pair_requires_addressed_blocking_anchor() -> None:
    assert _anchors_support_fix_pair([{"path": "a", "line": 1}])  # legacy: no resolution info
    assert _anchors_support_fix_pair([{"addressed_by_code": True}])
    assert not _anchors_support_fix_pair([{"addressed_by_code": False}, {"addressed_by_code": None}])
    assert not _anchors_support_fix_pair(
        [{"addressed_by_code": True, "blocking": False}, {"addressed_by_code": False, "blocking": True}]
    )
    assert _anchors_support_fix_pair([{"addressed_by_code": True, "blocking": True}])


def test_setuptools_scm_version_file_is_injected_into_base_archive(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "r")
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[tool.setuptools_scm]\nwrite_to = "src/pkg/_version.py"\n', encoding="utf-8"
    )
    base = _commit(repo, "base")
    (repo / "src" / "pkg" / "__init__.py").write_text("x = 2\n", encoding="utf-8")
    head = _commit(repo, "head")
    cand = ReviewSnapshotCandidate(
        repo="acme/pkg", pr_number=2, label="merge_ready", base_sha=base, head_sha=head,
        snapshot_ts="t", title="T", body="B", changed_files=["src/pkg/__init__.py"],
    )
    pkg = build_review_package(cand, repo, tmp_path / "pkg")
    with tarfile.open(pkg / "blind" / "base.tar.gz", "r:gz") as tf:
        names = tf.getnames()
        assert "src/pkg/_version.py" in names
        assert "src/pkg/__init__.py" in names
        assert b"+stoiceval" in tf.extractfile("src/pkg/_version.py").read()


def test_strip_pr_boilerplate() -> None:
    body = (
        "Fixes the thing.\n<!-- hidden -->\n## Checklist\n- [ ] tests\n- [ ] docs\n## Details\n"
        "Run /tag-and-rerun-ci to retry\nUpdated per review feedback\nReal explanation here."
    )
    out = strip_pr_boilerplate(body)
    assert "Checklist" not in out and "hidden" not in out
    assert "rerun" not in out and "per review" not in out.lower()
    assert "Real explanation here." in out and "Fixes the thing." in out and "## Details" in out


# --------------------------------------------------------------------------- grader
def _verdict(decision: str, issues: list[ReviewIssue] | None = None) -> ReviewVerdict:
    return ReviewVerdict(decision=decision, issues=issues or [])


def test_grader_v2_compat_and_v3_rules() -> None:
    gt_merge = {"task_id": "m", "label": "merge_ready", "anchors": []}
    block = _verdict("request_changes", [ReviewIssue(path="x.py", line=1, summary="s")])
    v2 = grade_review_verdict(block, gt_merge, poc_verified=True, scoring_version="v2")
    assert v2.total_score == -0.5 and v2.scoring_version == "v2" and v2.score_eligible is True

    # 31192-type: merge_ready + blocking verdict with a verified PoC -> no penalty, ineligible
    v3 = grade_review_verdict(block, gt_merge, poc_verified=True)
    assert v3.total_score == 0.0 and v3.false_positive_penalty == 0.0
    assert v3.score_eligible is False and v3.needs_adjudication is True and v3.extra_verified_finding is True
    # without a PoC the false block is still penalised
    assert grade_review_verdict(block, gt_merge).total_score == -0.5

    # 52465-type: right decision, unrelated finding, no PoC -> halved
    gt_rc = {
        "task_id": "r", "label": "request_changes",
        "anchors": [{"path": "mha.py", "line": None, "summary": "oom"}],
    }
    other = _verdict("request_changes", [ReviewIssue(path="test_x.py", line=3, summary="coverage")])
    g = grade_review_verdict(other, gt_rc)
    assert g.decision_score == 0.5 and g.anchor_hit is False
    # explicit semantic hit restores full credit
    assert grade_review_verdict(other, gt_rc, anchor_hit=True).decision_score == 1.0
    # a verified PoC also restores it and is recorded as an extra finding
    gp = grade_review_verdict(other, gt_rc, poc_verified=True)
    assert gp.decision_score == 1.0 and gp.extra_verified_finding is True

    # heuristic: same file within 10 lines hits
    gt_line = {"task_id": "l", "label": "request_changes", "anchors": [{"path": "a.py", "line": 50, "summary": "s"}]}
    near = _verdict("request_changes", [ReviewIssue(path="./a.py", line=58, summary="s")])
    assert grade_review_verdict(near, gt_line).anchor_hit is True
    far = _verdict("request_changes", [ReviewIssue(path="a.py", line=70, summary="s")])
    assert grade_review_verdict(far, gt_line).anchor_hit is False

    # only blocking anchors are used once any anchor carries a mark
    gt_marked = {
        "task_id": "k", "label": "request_changes",
        "anchors": [
            {"path": "a.py", "line": 50, "summary": "s", "blocking": False},
            {"path": "b.py", "line": 5, "summary": "s", "blocking": True},
        ],
    }
    assert grade_review_verdict(near, gt_marked).anchor_hit is False


def test_summary_excludes_ineligible_grades() -> None:
    ok = ReviewGrade("a", "merge_ready", "merge_ready", 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 100.0)
    bad = ReviewGrade("b", "merge_ready", "request_changes", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                      score_eligible=False, needs_adjudication=True)
    s = summarize_review_grades([ok, bad])
    assert s["count"] == 1 and s["ineligible_count"] == 1 and s["needs_adjudication_count"] == 1
    assert s["merge_ready_false_blocks"] == 0
    assert "anchor_hit_rate" in summarize_review_grades([])


def test_poc_invalid_failure_is_not_verified() -> None:
    assert _is_invalid_failure({"returncode": 1, "stderr": "ModuleNotFoundError: No module named 'x'", "stdout": ""})
    assert _is_invalid_failure({"returncode": 2, "stderr": "", "stdout": ""}, "pytest -q t.py")
    assert not _is_invalid_failure({"returncode": 1, "stderr": "", "stdout": "AssertionError"}, "pytest -q t.py")
    detail = {
        "verified": False,
        "pr_track": {"returncode": 1, "stdout": "", "stderr": "SyntaxError: bad"},
        "base_track": {"returncode": 0, "stdout": "", "stderr": ""},
    }
    assert classify_poc_outcome(detail) == "pr_invalid_failure"


# --------------------------------------------------------------------------- label gate
def test_label_gate_short_circuits_without_blocking_anchor(tmp_path: Path) -> None:
    pkg = _make_pkg(
        tmp_path, "gate",
        anchors=[ReviewAnchor(path="src/core.py", line=1, summary="please add a test", severity="test_coverage")],
    )
    mem = PitfallMemoryStore(tmp_path / "mem")
    llm = _LLM(label_blocking=False)
    rec = supervise_review_package(pkg, llm=llm, model="m", memory=mem)
    assert rec["decision"] == "reject"
    assert llm.label_calls == 1 and llm.other_calls == 0  # hygiene gate skipped
    assert rec["label_adjudication"]["label_supported"] is False
    gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))
    assert gt["anchors"][0]["blocking"] is False and gt["anchors"][0]["category"] == "nit"
    fact = mem.load_snapshot()["facts"][rec["distilled_fact_id"]]
    assert fact["path_prefixes"] == [] and fact["scope_level"] == "repo"
    # second call is a cache hit even though the gate rewrote ground_truth.json
    again = supervise_review_package(pkg, llm=llm, model="m", memory=None)
    assert again.get("cached") is True and llm.label_calls == 1


def test_label_gate_supported_continues_to_hygiene_gate(tmp_path: Path) -> None:
    pkg = _make_pkg(tmp_path, "gate2")
    llm = _LLM(
        label_blocking=True,
        responses=[{"decision": "accept", "findings": ["clean"], "improvements": [], "revised_instruction": None}],
    )
    rec = supervise_review_package(pkg, llm=llm, model="m")
    assert rec["decision"] == "accept" and llm.other_calls == 1
    gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))
    assert gt["anchors"][0]["blocking"] is True


def test_label_gate_ignores_merge_ready_and_can_be_disabled(tmp_path: Path) -> None:
    pkg = _make_pkg(tmp_path, "gate3", label="merge_ready", anchors=[])
    llm = _LLM(
        label_blocking=True,
        responses=[{"decision": "accept", "findings": ["clean"], "improvements": [], "revised_instruction": None}],
    )
    supervise_review_package(pkg, llm=llm, model="m")
    assert llm.label_calls == 0
    pkg2 = _make_pkg(tmp_path, "gate4")
    llm2 = _LLM(
        label_blocking=False,
        responses=[{"decision": "accept", "findings": ["clean"], "improvements": [], "revised_instruction": None}],
    )
    rec = supervise_review_package(pkg2, llm=llm2, model="m", label_adjudication=False)
    assert llm2.label_calls == 0 and rec["decision"] == "accept"


# --------------------------------------------------------------------------- arbitration
def test_arbitration_unanchored_agreement_triggers_llm(tmp_path: Path) -> None:
    pkg = _make_pkg(tmp_path, "arb")
    llm = _LLM(
        label_blocking=True,
        responses=[{
            "classification": "MODEL_FAILURE", "score_eligible": True,
            "evidence": ["e"], "recommended_action": "freeze",
        }],
    )
    grade = {"predicted_decision": "request_changes", "total_score": 0.5, "anchor_hit": False}
    res = arbitrate_review_trials(
        pkg,
        {"A": {"status": "ok", "grade": grade, "verdict": {"decision": "request_changes"}},
         "B": {"status": "ok", "grade": grade, "verdict": {"decision": "request_changes"}}},
        llm=llm, model="m",
    )
    assert llm.other_calls == 1 and res["classification"] == "MODEL_FAILURE"
    # anchored agreement stays free
    hit = {**grade, "anchor_hit": True}
    none = arbitrate_review_trials(
        pkg, {"A": {"status": "ok", "grade": hit}, "B": {"status": "ok", "grade": hit}}, llm=llm, model="m"
    )
    assert none["classification"] == "NONE" and llm.other_calls == 1


# --------------------------------------------------------------------------- memory
def test_review_memory_topics_and_rule_floor(tmp_path: Path) -> None:
    store = PitfallMemoryStore(tmp_path / "mem")
    f1 = store.record_lesson(
        repo="o/r", source_task_id="t1", source_pr=1, paths=["changelog/x.rst"],
        findings=["Anchors only ask for wording changes"], improvements=[],
        kind="review_curation_feedback", topic="label-from-nit",
    )
    f2 = store.record_lesson(
        repo="o/r", source_task_id="t3", source_pr=3, paths=[],
        findings=["Another nit-only label"], improvements=[],
        kind="review_curation_feedback", topic="label-from-nit",
    )
    store.record_lesson(
        repo="o/r", source_task_id="t4", source_pr=4, paths=[],
        findings=["Approved but has a bug"], improvements=[],
        kind="review_probe_quarantine", topic="approval-missed-defect",
    )
    assert f1["path_prefixes"] == [] and f1["topic"] == "label-from-nit"
    assert f1["statement"].startswith("If every maintainer anchor") and "Evidence:" in f1["statement"]
    assert f1["id"] != f2["id"]

    q = dict(task_id="t2", query_text="completely unrelated zebra words", paths=[])
    _, hits = store.retrieve_for_task(repo="o/r", pr_number=2, **q)
    topics = [h["topic"] for h in hits]
    assert topics.count("label-from-nit") == 1 and "approval-missed-defect" in topics  # one per topic
    # same PR is never leaked
    _, same_pr = store.retrieve_for_task(repo="o/r", pr_number=1, task_id="t1", query_text="zebra", paths=[])
    assert f1["id"] not in [h["id"] for h in same_pr]
    # another repository gets nothing
    _, other_repo = store.retrieve_for_task(repo="x/y", pr_number=2, **q)
    assert other_repo == []

    # non-review kinds keep the legacy topic taxonomy and path scoping
    legacy = store.record_lesson(
        repo="o/r", source_task_id="t9", source_pr=9, paths=["src/a/b.py"],
        findings=["Missing exception contract"], improvements=["state what it raises"], kind="review_feedback",
    )
    assert legacy["path_prefixes"] and legacy["topic"] == "missing-error-contract"


# --------------------------------------------------------------------------- probe
def test_probe_quarantines_verified_pocs(tmp_path: Path) -> None:
    pkg_a = _make_pkg(tmp_path, "pa", label="merge_ready", anchors=[], pr_number=11)
    pkg_b = _make_pkg(tmp_path, "pb", label="merge_ready", anchors=[], pr_number=12)
    pkg_c = _make_pkg(tmp_path, "pc", label="request_changes", pr_number=13)
    packages = tmp_path / "packages"
    packages.mkdir()
    rows = []
    for pkg, label in ((pkg_a, "merge_ready"), (pkg_b, "merge_ready"), (pkg_c, "request_changes")):
        gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))
        rows.append({"task_id": gt["task_id"], "repo": gt["repo"], "label": label,
                     "package_dir": str(pkg), "status": "ok"})
    atomic_write_json(packages / "manifest.json", {"tasks": rows})
    bug_task = rows[0]["task_id"]

    def runner(pkg_dir, gt, **kw):
        assert "Bug-hunt mode" in kw["prompt"]
        if gt["task_id"] == bug_task:
            return {
                "status": "ok",
                "verdict": {"decision": "request_changes", "confidence": 0.9, "poc_patch": "p", "poc_test_cmd": "c",
                            "issues": [{"path": "src/core.py", "line": 2, "category": "regression", "summary": "breaks X"}]},
                "poc_verified": True,
                "poc_detail": {"verified": True, "pr_track": {"returncode": 1}, "base_track": {"returncode": 0}},
            }
        return {"status": "ok", "verdict": {"decision": "merge_ready", "confidence": 0.8, "issues": [],
                                              "poc_patch": "", "poc_test_cmd": ""},
                "poc_verified": False, "poc_detail": None}

    out = tmp_path / "probe.json"
    rep = probe_latent_defects(
        packages, model="m", api_base="http://x", memory_dir=tmp_path / "mem", out_path=out, runner=runner
    )
    assert rep["counts"]["quarantined"] == 1 and rep["counts"]["clean_after_probe"] == 1
    assert rep["counts"]["skipped_label"] == 1
    assert bug_task not in rep["approved_task_ids"] and len(rep["approved_task_ids"]) == 2
    assert rep["quarantined"][0]["task_id"] == bug_task
    assert json.loads(out.read_text(encoding="utf-8"))["counts"] == rep["counts"]
    facts = PitfallMemoryStore(tmp_path / "mem").load_snapshot()["facts"]
    assert any(f["topic"] == "approval-missed-defect" for f in facts.values())


# --------------------------------------------------------------------------- smoke
def test_touched_test_files_and_smoke(tmp_path: Path) -> None:
    patch = (
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/tests/test_a.py b/tests/test_a.py\n--- a/tests/test_a.py\n+++ b/tests/test_a.py\n@@ -1 +1 @@\n-x\n+y\n"
    )
    assert touched_test_files(patch) == ["tests/test_a.py"]

    repo = _init_repo(tmp_path / "r")
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='t'\nversion='0'\n", encoding="utf-8")
    (repo / "tests" / "test_a.py").write_text("def test_one():\n    assert True\n", encoding="utf-8")
    base = _commit(repo, "base")
    (repo / "tests" / "test_a.py").write_text(
        "def test_one():\n    assert True\n\n\ndef test_two():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    head = _commit(repo, "head")
    cand = ReviewSnapshotCandidate(
        repo="acme/t", pr_number=5, label="merge_ready", base_sha=base, head_sha=head,
        snapshot_ts="t", title="T", body="B", changed_files=["tests/test_a.py"],
    )
    pkg = build_review_package(cand, repo, tmp_path / "pkg")
    res = smoke_review_package(pkg, timeout_sec=120)
    assert res["status"] == "ok", res
    assert json.loads((pkg / "env_smoke.json").read_text(encoding="utf-8"))["status"] == "ok"


# --------------------------------------------------------------------------- snapshot selection (anchor-carrying commits)
def test_snapshot_prefers_commit_that_carries_anchors_over_empty_changes_requested() -> None:
    x, y = "1" * 40, "2" * 40
    thread = _thread("This can crash on empty input", commit=y)
    thread["comments"]["nodes"][0]["createdAt"] = "2026-01-01T09:00:00Z"
    pr = _pr(
        40,
        reviews=[_review("CHANGES_REQUESTED", x)],
        threads=[
            thread,
            _thread("Another leak here", commit=y),
            _thread("Wrong result for None", commit=y),
        ],
    )
    cands, _ = classify_pr_candidates("org/repo", [pr])
    assert len(cands) == 1 and cands[0].label == "request_changes"
    assert cands[0].head_sha == y
    assert cands[0].label_rule == "commented_fallback"
    assert cands[0].snapshot_ts == "2026-01-01T09:00:00Z"
    assert len(cands[0].anchors) == 3 and cands[0].context_anchors == []


def test_snapshot_changes_requested_outranks_more_anchors() -> None:
    x, y = "3" * 40, "4" * 40
    pr = _pr(
        41,
        reviews=[_review("CHANGES_REQUESTED", x)],
        threads=[
            _thread("This breaks callers", commit=x),
            _thread("Leak one", commit=y),
            _thread("Leak two", commit=y),
            _thread("Leak three", commit=y),
        ],
    )
    cands, _ = classify_pr_candidates("org/repo", [pr])
    assert cands[0].head_sha == x and cands[0].label_rule == "changes_requested_state"
    assert len(cands[0].anchors) == 1 and len(cands[0].context_anchors) == 3


def test_hardware_filter_can_be_disabled_for_calibration() -> None:
    head = "5" * 40
    pr = _pr(42, head=head, reviews=[_review("APPROVED", head)], body="Benchmarked on Blackwell B300")
    pr["files"] = {"nodes": [{"path": "python/sglang/srt/layers/moe.py"}]}
    cands, stats = classify_pr_candidates("sgl-project/sglang", [pr])
    assert cands == [] and stats["excluded_4090"] == 1
    cands, stats = classify_pr_candidates("sgl-project/sglang", [pr], hardware_filter=False)
    assert [c.pr_number for c in cands] == [42] and stats["excluded_4090"] == 0
