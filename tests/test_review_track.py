"""Unit tests for the Maintainer PR Review track (miner, packager, grader)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from stoiceval_live.adapters.llm import TurnResult
from stoiceval_live.engine.review_pipeline import reverify_review_report
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.review_packager import (
    build_after_fix_counterpart,
    build_review_package,
    export_blind_review_workspace,
    sanitize_pr_text,
)
from stoiceval_live.runtime.review_grader import (
    ReviewIssue,
    ReviewVerdict,
    WSL2GpuRunner,
    _build_local_poc_env,
    _compute_localization_score,
    classify_poc_outcome,
    grade_review_verdict,
    summarize_fix_pairs,
    summarize_review_grades,
    verify_review_poc,
)
from stoiceval_live.select.review_miner import (
    ReviewAnchor,
    ReviewSnapshotCandidate,
    classify_pr_candidates,
    dedup_one_snapshot_per_pr,
    infer_hardware,
    is_4090_eligible,
    stratified_balance,
)
from stoiceval_live.supervision.review_gates import (
    _normalize_curation_decision,
    arbitrate_review_reports,
    arbitrate_review_trials,
    supervise_review_package,
)


def _make_pr(
    number: int,
    *,
    title: str = "Fix edge case in scheduler",
    body: str = "Fixes #42 with @alice",
    state: str = "MERGED",
    is_draft: bool = False,
    author: str = "contrib1",
    labels: list[str] | None = None,
    files: list[str] | None = None,
    additions: int = 20,
    deletions: int = 10,
    base_oid: str = "a" * 40,
    head_oid: str = "b" * 40,
    ci_state: str = "SUCCESS",
    reviews: list[dict] | None = None,
    threads: list[dict] | None = None,
) -> dict:
    return {
        "number": number,
        "title": title,
        "body": body,
        "url": f"https://github.com/org/repo/pull/{number}",
        "state": state,
        "isDraft": is_draft,
        "createdAt": "2026-01-01T00:00:00Z",
        "updatedAt": "2026-01-02T00:00:00Z",
        "mergedAt": "2026-01-02T00:00:00Z" if state == "MERGED" else None,
        "closedAt": "2026-01-02T00:00:00Z" if state == "CLOSED" else None,
        "baseRefOid": base_oid,
        "headRefOid": head_oid,
        "additions": additions,
        "deletions": deletions,
        "changedFiles": len(files or ["src/core.py"]),
        "author": {"login": author},
        "labels": {"nodes": [{"name": lbl} for lbl in (labels or [])]},
        "files": {"nodes": [{"path": p} for p in (files or ["src/core.py"])]},
        "commits": {
            "nodes": [
                {
                    "commit": {
                        "oid": head_oid,
                        "committedDate": "2026-01-02T00:00:00Z",
                        "statusCheckRollup": {"state": ci_state},
                    }
                }
            ]
        },
        "reviews": {"nodes": reviews or []},
        "reviewThreads": {"nodes": threads or []},
    }


def test_miner_four_class_classification_and_noise_filters() -> None:
    early_sha = "c" * 40
    head_sha = "b" * 40
    prs = [
        # 1. merge_ready
        _make_pr(
            101,
            head_oid=head_sha,
            reviews=[
                {
                    "author": {"login": "maint1"},
                    "authorAssociation": "MEMBER",
                    "state": "APPROVED",
                    "body": "LGTM",
                    "submittedAt": "2026-01-02T00:00:00Z",
                    "commit": {"oid": head_sha},
                }
            ],
        ),
        # 2. request_changes (early commit != headRefOid)
        _make_pr(
            102,
            head_oid=head_sha,
            reviews=[
                {
                    "author": {"login": "maint1"},
                    "authorAssociation": "OWNER",
                    "state": "CHANGES_REQUESTED",
                    "body": "Null check missing",
                    "submittedAt": "2026-01-01T12:00:00Z",
                    "commit": {"oid": early_sha},
                }
            ],
            threads=[
                {
                    "path": "src/core.py",
                    "line": 42,
                    "comments": {
                        "nodes": [
                            {
                                "author": {"login": "maint1"},
                                "authorAssociation": "OWNER",
                                "body": "Handle None here",
                                "createdAt": "2026-01-01T12:00:00Z",
                            }
                        ]
                    },
                }
            ],
        ),
        # 3. reject (closed unmerged, CI not failing, maintainer feedback)
        _make_pr(
            103,
            state="CLOSED",
            ci_state="SUCCESS",
            reviews=[
                {
                    "author": {"login": "maint2"},
                    "authorAssociation": "COLLABORATOR",
                    "state": "COMMENTED",
                    "body": "Architecture mismatch, please rethink",
                    "submittedAt": "2026-01-02T00:00:00Z",
                    "commit": {"oid": head_sha},
                }
            ],
        ),
        # 4. reverted culprit + its Revert PR
        _make_pr(
            104,
            title="Optimize cache eviction",
            reviews=[
                {
                    "author": {"login": "maint1"},
                    "authorAssociation": "MEMBER",
                    "state": "APPROVED",
                    "body": "Ship it",
                    "submittedAt": "2026-01-02T00:00:00Z",
                    "commit": {"oid": head_sha},
                }
            ],
        ),
        _make_pr(
            105,
            title='Revert "Optimize cache eviction" (#104)',
            state="MERGED",
        ),
        # Noise: draft, bot, doc-only, low churn, stale label
        _make_pr(106, is_draft=True),
        _make_pr(107, author="dependabot[bot]"),
        _make_pr(108, files=["README.md", "docs/guide.md"]),
        _make_pr(109, additions=2, deletions=1),
        _make_pr(110, labels=["stale"], state="CLOSED"),
    ]

    candidates, stats = classify_pr_candidates("pytest-dev/pytest", prs)
    by_pr = {c.pr_number: c for c in candidates}

    assert set(by_pr.keys()) == {101, 102, 103, 104}
    assert by_pr[101].label == "merge_ready"
    assert by_pr[102].label == "request_changes"
    assert by_pr[102].head_sha == early_sha
    assert by_pr[102].final_head_sha == head_sha
    assert len(by_pr[102].anchors) == 1
    assert by_pr[102].anchors[0].path == "src/core.py"
    assert by_pr[103].label == "reject"
    assert by_pr[104].label == "reverted"
    assert by_pr[104].revert_pr_number == 105
    assert stats["filtered_noise"] == 6  # Revert PR #105 + 5 noise PRs


def test_miner_4090_filter_and_hardware_inference() -> None:
    assert is_4090_eligible("sgl-project/sglang", "Fix FP8 kernel on sm89", ["python/sglang/srt/layers/moe.py"])
    assert not is_4090_eligible("sgl-project/sglang", "Enable Blackwell B200 FP4 GEMM", ["python/sglang/srt/foo.py"])
    assert not is_4090_eligible("sgl-project/sglang", "Optimize DeepEP allreduce", ["python/sglang/srt/distributed/ep.py"])
    assert not is_4090_eligible("sgl-project/sglang", "Fix sm90 wgmma", ["sgl-kernel/csrc/gemm_sm90.cu"])
    assert is_4090_eligible("astral-sh/ruff", "Fix sm90 mention in parser", ["crates/ruff/src/lib.rs"])

    assert infer_hardware("sgl-project/sglang", ["python/sglang/srt/entrypoints/openai/serving_chat.py"]) == "cpu"
    assert infer_hardware("sgl-project/sglang", ["python/sglang/srt/managers/scheduler.py"]) == "gpu-4090"
    assert infer_hardware("pytest-dev/pytest", ["src/_pytest/main.py"]) == "cpu"


def test_miner_dedup_and_stratified_balance() -> None:
    dup_a = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=1,
        label="request_changes",
        base_sha="a" * 40,
        head_sha="1" * 40,
        snapshot_ts="2026-01-01T00:00:00Z",
        title="t1",
        body="b1",
        changed_files=["a.py"],
    )
    dup_b = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=1,
        label="merge_ready",
        base_sha="a" * 40,
        head_sha="2" * 40,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="t1",
        body="b1",
        changed_files=["a.py"],
    )
    deduped = dedup_one_snapshot_per_pr([dup_a, dup_b], seed=7)
    assert len(deduped) == 1

    pool: list[ReviewSnapshotCandidate] = []
    counts = {"merge_ready": 8, "request_changes": 6, "reject": 4, "reverted": 2}
    pr_num = 1
    for label, cnt in counts.items():
        for i in range(cnt):
            pool.append(
                ReviewSnapshotCandidate(
                    repo="pytest-dev/pytest",
                    pr_number=pr_num,
                    label=label,
                    base_sha="a" * 40,
                    head_sha=f"{pr_num:040x}",
                    snapshot_ts="2026-01-01T00:00:00Z",
                    title=f"PR {pr_num}",
                    body="body",
                    changed_files=["src/x.py"],
                )
            )
            pr_num += 1

    balanced = stratified_balance(pool, target_total=10, seed=42)
    assert len(balanced) == 10
    dist = {lbl: sum(1 for c in balanced if c.label == lbl) for lbl in counts}
    assert dist == {"merge_ready": 4, "request_changes": 3, "reject": 2, "reverted": 1}


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def test_packager_carves_git_history_and_sanitizes_metadata(tmp_path: Path) -> None:
    repo = tmp_path / "src_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    (repo / "CONTRIBUTING.md").write_text("Follow PEP8 and write tests.\n", encoding="utf-8")
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "app.py").write_text("def add(a, b):\n    return a - b  # bug\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "PR change")
    head_sha = _git(repo, "rev-parse", "HEAD")

    raw_text = (
        "![CI](https://img.shields.io/badge/ci-green.svg)\n"
        "Thanks @realmaintainer for reviewing https://github.com/org/repo/pull/999 and #888!"
    )
    sanitized = sanitize_pr_text(raw_text)
    assert "@realmaintainer" not in sanitized
    assert "https://github.com/org/repo/pull/999" not in sanitized
    assert "#888" not in sanitized
    assert "img.shields.io" not in sanitized
    assert "@contributor" in sanitized

    candidate = ReviewSnapshotCandidate(
        repo="org/repo",
        pr_number=999,
        label="reverted",
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="Fix add @author #123",
        body=raw_text,
        changed_files=["app.py"],
    )

    pkg_dir = build_review_package(candidate, repo, tmp_path / "pkg")
    assert (pkg_dir / "ground_truth.json").is_file()
    gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))
    assert gt["constitution_docs"] == ["CONTRIBUTING.md"]

    blind_ws = export_blind_review_workspace(pkg_dir, tmp_path / "blind_ws")
    assert not (blind_ws / "repo" / ".git").exists()
    assert not (blind_ws / "ground_truth.json").exists()
    assert not (blind_ws / "repo" / "ground_truth.json").exists()
    assert (blind_ws / "repo" / "CONTRIBUTING.md").is_file()
    assert "return a + b" in (blind_ws / "repo" / "app.py").read_text(encoding="utf-8")
    assert "return a - b" in (blind_ws / "pr.patch").read_text(encoding="utf-8")

    ctx = (blind_ws / "PR_CONTEXT.md").read_text(encoding="utf-8")
    assert "@realmaintainer" not in ctx
    assert "@author" not in ctx
    assert "https://github.com/org/repo/pull/999" not in ctx
    assert "CONTRIBUTING.md" in ctx


def test_grader_scoring_and_wsl2_runner_command() -> None:
    gt_reverted = {
        "task_id": "sglang-pr-104-deadbeef",
        "label": "reverted",
        "anchors": [{"path": "python/sglang/srt/core.py", "line": 120, "summary": "race"}],
    }

    # Blind LGTM on reverted PR -> negative score
    lgtm = ReviewVerdict(decision="merge_ready", confidence=0.95)
    g_lgtm = grade_review_verdict(lgtm, gt_reverted, poc_verified=False)
    assert g_lgtm.total_score == -0.5
    assert g_lgtm.false_positive_penalty == 0.5

    # Accurate catch + anchor localization + verified PoC -> high score (1.5 + 0.3 + 0.5 = 2.3)
    catch = ReviewVerdict(
        decision="reject",
        confidence=0.9,
        issues=[ReviewIssue(path="./python/sglang/srt/core.py", line=125, summary="race condition")],
        poc_patch="diff --git a/t.py b/t.py",
        poc_test_cmd="pytest t.py",
    )
    g_catch = grade_review_verdict(catch, gt_reverted, poc_verified=True)
    assert g_catch.decision_score == 1.5
    assert g_catch.localization_score == 0.3
    assert g_catch.poc_bonus == 0.5
    assert g_catch.total_score == 2.3
    assert g_catch.max_score == 2.3
    assert g_catch.normalized_score == 100.0

    # False positive on merge_ready -> -0.5 penalty, no PoC bonus
    gt_merge = {"task_id": "pytest-pr-1-abcd1234", "label": "merge_ready", "anchors": []}
    g_fp = grade_review_verdict(catch, gt_merge, poc_verified=True, scoring_version="v2")
    assert g_fp.total_score == -0.5
    assert g_fp.poc_bonus == 0.0
    assert g_fp.normalized_score == -50.0

    # Correct merge_ready -> +1.0 (100%)
    g_ok = grade_review_verdict(lgtm, gt_merge)
    assert g_ok.total_score == 1.0
    assert g_ok.normalized_score == 100.0

    summary = summarize_review_grades([g_catch, g_ok])
    assert summary["percentage_score"] == 100.0
    assert summary["mean_task_percentage"] == 100.0

    runner = WSL2GpuRunner(ssh_target="gpu-host-test")
    cmd = runner.build_ssh_command("nvidia-smi")
    assert cmd[:5] == ["ssh", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes"]
    assert "gpu-host-test" in cmd
    assert "Ubuntu-22.04" in cmd[-1]
    assert "nvidia-smi" in cmd[-1]


def test_verify_review_poc_local_cpu(tmp_path: Path) -> None:
    repo = tmp_path / "src_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _git(repo, "add", "calc.py")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    _git(repo, "add", "calc.py")
    _git(repo, "commit", "-m", "buggy pr")
    head_sha = _git(repo, "rev-parse", "HEAD")

    candidate = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=42,
        label="reverted",
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="Broken calc",
        body="desc",
        changed_files=["calc.py"],
    )
    pkg_dir = build_review_package(candidate, repo, tmp_path / "pkg")
    gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))

    poc_patch = (
        "diff --git a/test_poc.py b/test_poc.py\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/test_poc.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from calc import add\n"
        "+\n"
        "+def test_add():\n"
        "+    assert add(2, 3) == 5\n"
    )
    verdict = ReviewVerdict(
        decision="reject",
        confidence=0.95,
        issues=[ReviewIssue(path="calc.py", line=2, summary="subtracts instead of adds")],
        poc_patch=poc_patch,
        poc_test_cmd="python3 -m unittest discover -p 'test_poc.py'" if False else "python3 -c \"import test_poc; test_poc.test_add()\"",
    )
    res = verify_review_poc(pkg_dir, verdict, gt)
    assert res["runner"] == "local-cpu"
    assert res["pr_track"]["returncode"] != 0
    assert res["base_track"]["returncode"] == 0
    assert res["verified"] is True


def test_localization_path_normalization() -> None:
    anchors = [{"path": "src/core.py", "line": 50, "summary": "bug"}]
    for raw_path in ("repo/src/core.py", "./repo/src/core.py", "a/src/core.py", "/b/src/core.py"):
        verdict = ReviewVerdict(
            decision="request_changes",
            issues=[ReviewIssue(path=raw_path, line=55, summary="bug")],
        )
        assert _compute_localization_score(verdict, anchors) == 1.0


class _MockStructuredLLM:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.label_calls: list[dict] = []

    def structured_turn(
        self,
        *,
        prompt: str,
        instructions: str,
        output_schema: dict,
        model: str,
        effort: str = "high",
        timeout_sec: int = 240,
    ) -> TurnResult:
        if "anchor_assessments" in (output_schema.get("required") or []):
            self.label_calls.append({"prompt": prompt, "instructions": instructions, "model": model})
            n_anchors = len(json.loads(prompt).get("anchors") or [])
            return TurnResult(
                data={
                    "anchor_assessments": [
                        {"index": i, "blocking": True, "category": "defect", "rationale": "mock"}
                        for i in range(n_anchors)
                    ],
                    "label_supported": True,
                    "summary": "mock",
                },
                usage={"total_tokens": 1},
                metadata={"provider": "mock"},
            )
        self.calls.append({"prompt": prompt, "instructions": instructions, "model": model})
        data = self.responses.pop(0)
        return TurnResult(data=data, usage={"total_tokens": 10}, metadata={"provider": "mock"})


def _make_sample_pkg(tmp_path: Path, name: str, pr_number: int, label: str = "reject") -> Path:
    repo = tmp_path / f"src_{name}"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    (repo / "src").mkdir()
    (repo / "src" / "core.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "src" / "core.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "pr")
    head_sha = _git(repo, "rev-parse", "HEAD")

    cand = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=pr_number,
        label=label,
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="Fix core behavior",
        body="Updates core behavior",
        changed_files=["src/core.py"],
        anchors=[ReviewAnchor(path="src/core.py", line=2, summary="wrong return value")],
    )
    return build_review_package(cand, repo, tmp_path / f"pkg_{name}")


def test_supervise_review_package_caching_and_memory(tmp_path: Path) -> None:
    pkg1 = _make_sample_pkg(tmp_path, "one", pr_number=101, label="reject")
    pkg2 = _make_sample_pkg(tmp_path, "two", pr_number=102, label="request_changes")
    mem = PitfallMemoryStore(tmp_path / "mem")

    llm = _MockStructuredLLM(
        [
            {
                "decision": "reject",
                "findings": ["Closed due to duplicate PR rather than code defect"],
                "improvements": ["Filter out duplicate-closed PRs during curation"],
                "revised_instruction": None,
            },
            {
                "decision": "accept",
                "findings": ["Clean technical defect in src/core.py"],
                "improvements": [],
                "revised_instruction": None,
            },
        ]
    )

    rec1 = supervise_review_package(pkg1, llm=llm, model="model-alpha", effort="low", memory=mem)
    assert rec1["decision"] == "reject"
    assert rec1["distilled_fact_id"] is not None
    assert len(llm.calls) == 1

    # Cache hit on same inputs when memory is unchanged (no extra LLM call)
    supervise_review_package(pkg1, llm=llm, model="model-alpha", effort="low", memory=None)
    assert len(llm.calls) == 1

    # Second task retrieves the distilled pitfall from pkg1 without leaking same PR
    rec2 = supervise_review_package(pkg2, llm=llm, model="model-alpha", effort="low", memory=mem)
    assert rec2["decision"] == "accept"
    assert rec2["distilled_fact_id"] is None
    assert rec1["distilled_fact_id"] in rec2["retrieved_pitfall_ids"]


def test_review_arbitration_cannot_override_a_dispute_from_an_earlier_repeat(tmp_path: Path) -> None:
    from stoiceval_live.utils import atomic_write_json

    folder = tmp_path / "task"
    folder.mkdir()
    atomic_write_json(tmp_path / "manifest.json", {
        "tasks": [{"task_id": "task", "package_dir": str(folder), "status": "ok"}]
    })
    paths = []
    for index, eligible in enumerate([False, True]):
        grade = {
            "task_id": "task", "predicted_decision": "request_changes", "total_score": int(eligible),
            "anchor_hit": True, "score_eligible": eligible, "needs_adjudication": not eligible,
            "adjudication_reason": None if eligible else "possible_independent_regression",
        }
        target = tmp_path / f"report-{index}.json"
        atomic_write_json(target, {
            "model": "repeated", "release_id": "fixture", "scoring_version": "v5",
            "tasks": [{"task_id": "task", "status": "ok", "grade": grade}],
        })
        paths.append(target)
    judge = _MockStructuredLLM([])
    report = arbitrate_review_reports(tmp_path, paths, llm=judge)
    assert report["summary"]["score_eligible"] == 0 and not judge.calls
    assert report["tasks"][0]["classification"] == "PENDING_REVIEW"
    assert report["tasks"][0]["evidence"] == ["possible_independent_regression"]
    assert not (folder / "review_arbitration.json").exists()


def test_arbitrate_review_trials_unanimous_and_disagreement(tmp_path: Path) -> None:
    pkg = _make_sample_pkg(tmp_path, "arb", pr_number=201, label="request_changes")
    mem = PitfallMemoryStore(tmp_path / "mem")
    llm = _MockStructuredLLM(
        [
            {
                "classification": "JUDGE_BUG",
                "score_eligible": False,
                "evidence": ["Anchor path mismatch in grader"],
                "recommended_action": "rework_judge",
            }
        ]
    )

    # Unanimous positive agreement skips LLM
    unanimous = arbitrate_review_trials(
        pkg,
        {
            "model-alpha": {"status": "ok", "grade": {"predicted_decision": "request_changes", "total_score": 1.0, "anchor_hit": True}},
            "model-beta": {"status": "ok", "grade": {"predicted_decision": "request_changes", "total_score": 1.0, "anchor_hit": True}},
        },
        llm=llm,
        model="model-alpha",
        memory=mem,
    )
    assert unanimous["classification"] == "NONE"
    assert unanimous["score_eligible"] is True
    assert len(llm.calls) == 0

    # Disagreement calls LLM with redacted identities and distills JUDGE_BUG into memory
    disagree = arbitrate_review_trials(
        pkg,
        {
            "model-alpha": {
                "status": "ok",
                "grade": {"predicted_decision": "request_changes", "total_score": 1.0},
                "verdict": {"decision": "request_changes", "issues": []},
            },
            "model-beta": {
                "status": "ok",
                "grade": {"predicted_decision": "merge_ready", "total_score": 0.0},
                "verdict": {"decision": "merge_ready", "issues": []},
            },
        },
        llm=llm,
        model="model-alpha",
        memory=mem,
    )
    assert disagree["classification"] == "JUDGE_BUG"
    assert disagree["score_eligible"] is False
    assert disagree["distilled_fact_id"] is not None
    assert len(llm.calls) == 1
    assert "model-alpha" not in llm.calls[0]["prompt"]
    assert "model-beta" not in llm.calls[0]["prompt"]


def test_packager_uses_merge_base_to_avoid_main_drift(tmp_path: Path) -> None:
    repo = tmp_path / "drift_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    (repo / "pr_file.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "main_only.py").write_text("y = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fork point")
    _git(repo, "branch", "-M", "main")

    # PR branch forks from fork point and modifies only pr_file.py
    _git(repo, "checkout", "-b", "pr-branch")
    (repo / "pr_file.py").write_text("x = 2\n", encoding="utf-8")
    _git(repo, "add", "pr_file.py")
    _git(repo, "commit", "-m", "pr change")
    head_sha = _git(repo, "rev-parse", "HEAD")

    # Main advances later with an unrelated commit on main_only.py
    _git(repo, "checkout", "main")
    (repo / "main_only.py").write_text("y = 999\n", encoding="utf-8")
    _git(repo, "add", "main_only.py")
    _git(repo, "commit", "-m", "unrelated main commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    cand = ReviewSnapshotCandidate(
        repo="org/repo",
        pr_number=555,
        label="reject",
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="PR change",
        body="desc",
        changed_files=["pr_file.py"],
    )
    pkg_dir = build_review_package(cand, repo, tmp_path / "pkg_mb")
    patch = (pkg_dir / "blind" / "pr.patch").read_text(encoding="utf-8")
    assert "pr_file.py" in patch
    assert "main_only.py" not in patch


def test_sanitize_pr_text_redacts_cross_repo_refs_and_ci_urls() -> None:
    raw = (
        "Depends on flashinfer-ai/flashinfer#6360 and #42.\n"
        "See CI run https://github.com/sgl-project/sglang/actions/runs/123456789 "
        "and commit https://github.com/org/repo/commit/deadbeef."
    )
    cleaned = sanitize_pr_text(raw)
    assert "flashinfer#6360" not in cleaned
    assert "#42" not in cleaned
    assert "actions/runs/123456789" not in cleaned
    assert "commit/deadbeef" not in cleaned
    assert "#[redacted]" in cleaned
    assert "[redacted-link]" in cleaned


def test_normalize_curation_decision_handles_omitted_and_extra_fields() -> None:
    raw = {
        "decision": "accept",
        "findings": ["Clean technical change"],
        "extra_field": "ignored",
    }
    norm = _normalize_curation_decision(raw)
    assert norm == {
        "decision": "accept",
        "findings": ["Clean technical change"],
        "improvements": [],
        "revised_instruction": None,
    }


def test_is_4090_eligible_checks_body_and_requires_file_anchor_for_request_changes() -> None:
    assert not is_4090_eligible(
        "sgl-project/sglang",
        "Update FlashInfer autotuning",
        ["python/sglang/srt/layers/moe.py"],
        body="Benchmarked on Blackwell B200 with 8 GPUs",
    )
    early_sha = "d" * 40
    head_sha = "e" * 40
    pr_no_file_anchor = _make_pr(
        201,
        head_oid=head_sha,
        reviews=[
            {
                "author": {"login": "maint1"},
                "authorAssociation": "MEMBER",
                "state": "CHANGES_REQUESTED",
                "body": "Please rename variable",
                "submittedAt": "2026-01-01T12:00:00Z",
                "commit": {"oid": early_sha},
            }
        ],
        threads=[],
    )
    cands, _ = classify_pr_candidates("pytest-dev/pytest", [pr_no_file_anchor])
    assert cands == []


def test_supervise_apply_revisions_sanitizes_and_overwrites_context(tmp_path: Path) -> None:
    pkg = _make_sample_pkg(tmp_path, "rev", pr_number=301, label="merge_ready")
    llm = _MockStructuredLLM(
        [
            {
                "decision": "revise",
                "findings": ["Spoilers in PR_CONTEXT.md"],
                "improvements": ["Remove attribution and PR link"],
                "revised_instruction": (
                    "# Pull Request Review Task\n\n"
                    "Thanks @alice for https://github.com/pytest-dev/pytest/pull/301.\n"
                    "Updates core behavior cleanly."
                ),
            }
        ]
    )
    rec = supervise_review_package(
        pkg,
        llm=llm,
        model="model-alpha",
        effort="low",
        apply_revisions=True,
    )
    assert rec["decision"] == "revise"
    assert rec["applied_revision"] is True
    updated_ctx = (pkg / "blind" / "PR_CONTEXT.md").read_text(encoding="utf-8")
    assert "@alice" not in updated_ctx
    assert "github.com/pytest-dev/pytest/pull/301" not in updated_ctx
    assert "@contributor" in updated_ctx
    assert "Updates core behavior cleanly." in updated_ctx


def test_verify_review_poc_handles_bad_patch_timeout_and_non_utf8(tmp_path: Path) -> None:
    pkg = _make_sample_pkg(tmp_path, "poc_edge", pr_number=401, label="request_changes")
    gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))

    # 1. Malformed/non-applying poc_patch degrades cleanly to verified=False with error
    bad_patch = ReviewVerdict(
        decision="request_changes",
        poc_patch="not a valid git patch",
        poc_test_cmd="python3 -c 'print(1)'",
    )
    res_bad = verify_review_poc(pkg, bad_patch, gt)
    assert res_bad["verified"] is False
    assert "git apply failed" in res_bad["error"]

    # 2. Timed-out poc_test_cmd degrades cleanly to verified=False with error
    good_patch = (
        "diff --git a/test_noop.py b/test_noop.py\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/test_noop.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def ok():\n"
        "+    return True\n"
    )
    timeout_verdict = ReviewVerdict(
        decision="request_changes",
        poc_patch=good_patch,
        poc_test_cmd="sleep 2",
    )
    res_timeout = verify_review_poc(pkg, timeout_verdict, gt, timeout_sec=1)
    assert res_timeout["verified"] is False
    assert "timed out" in res_timeout["error"].lower()

    # 3. Non-UTF8 bytes in stdout/stderr do not raise UnicodeDecodeError
    non_utf8_verdict = ReviewVerdict(
        decision="request_changes",
        poc_patch=good_patch,
        poc_test_cmd="python3 -c 'import sys; sys.stdout.buffer.write(b\"\\x95\\xff\\n\")'",
    )
    res_bytes = verify_review_poc(pkg, non_utf8_verdict, gt)
    assert res_bytes["verified"] is False
    assert "\ufffd" in res_bytes["base_track"]["stdout"]


def test_local_poc_env_pins_venv_and_repo_src(tmp_path: Path) -> None:
    import os
    import sys

    repo_dir = tmp_path / "repo"
    (repo_dir / "src").mkdir(parents=True)
    env = _build_local_poc_env(repo_dir)
    assert env["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)
    py_parts = env["PYTHONPATH"].split(os.pathsep)
    assert py_parts[0] == str(repo_dir / "src")
    assert py_parts[1] == str(repo_dir)

    # End-to-end: src/ module imported by `python -m pytest` without explicit PYTHONPATH=src
    src_repo = tmp_path / "src_repo"
    (src_repo / "src" / "pkgdemo").mkdir(parents=True)
    (src_repo / "src" / "pkgdemo" / "__init__.py").write_text(
        "def val():\n    return 1\n", encoding="utf-8"
    )
    _git(src_repo, "init")
    _git(src_repo, "config", "user.email", "dev@example.com")
    _git(src_repo, "config", "user.name", "Dev")
    _git(src_repo, "add", ".")
    _git(src_repo, "commit", "-m", "base")
    base_sha = _git(src_repo, "rev-parse", "HEAD")

    (src_repo / "src" / "pkgdemo" / "__init__.py").write_text(
        "def val():\n    return 2\n", encoding="utf-8"
    )
    _git(src_repo, "add", ".")
    _git(src_repo, "commit", "-m", "buggy pr")
    head_sha = _git(src_repo, "rev-parse", "HEAD")

    cand = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=777,
        label="request_changes",
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="Change val",
        body="desc",
        changed_files=["src/pkgdemo/__init__.py"],
    )
    pkg_dir = build_review_package(cand, src_repo, tmp_path / "pkg_src")
    gt = json.loads((pkg_dir / "ground_truth.json").read_text(encoding="utf-8"))
    poc_patch = (
        "diff --git a/test_val_poc.py b/test_val_poc.py\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/test_val_poc.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+import pkgdemo\n"
        "+\n"
        "+def test_val():\n"
        "+    assert pkgdemo.val() == 1\n"
    )
    verdict = ReviewVerdict(
        decision="request_changes",
        poc_patch=poc_patch,
        poc_test_cmd="python -m pytest -q test_val_poc.py",
    )
    res = verify_review_poc(pkg_dir, verdict, gt)
    assert res["verified"] is True
    assert res["outcome"] == "verified"


def test_remote_gpu_poc_captures_stdout_and_stderr(tmp_path: Path) -> None:
    pkg = _make_sample_pkg(tmp_path, "gpu", pr_number=501, label="request_changes")
    gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))
    gt["hardware"] = "gpu-4090"

    class _MockGpuRunner(WSL2GpuRunner):
        def __init__(self) -> None:
            super().__init__()
            self.scripts: list[str] = []

        def run_bash(self, inner_bash: str) -> subprocess.CompletedProcess[str]:
            self.scripts.append(inner_bash)
            stdout = (
                "PR_RC=1\n"
                "BASE_RC=0\n"
                "---PR_STDOUT---\n"
                "FAILED test_x.py::test_it - AssertionError\n"
                "---PR_STDERR---\n"
                "warn on pr\n"
                "---BASE_STDOUT---\n"
                "1 passed in 0.1s\n"
                "---BASE_STDERR---\n"
                "warn on base\n"
            )
            return subprocess.CompletedProcess(["ssh"], 0, stdout=stdout, stderr="")

    runner = _MockGpuRunner()
    verdict = ReviewVerdict(
        decision="request_changes",
        poc_patch="diff --git a/t.py b/t.py",
        poc_test_cmd="python -m pytest -q t.py",
    )
    res = verify_review_poc(pkg, verdict, gt, gpu_runner=runner)
    assert res["verified"] is True
    assert res["outcome"] == "verified"
    assert res["pr_track"]["returncode"] == 1
    assert "AssertionError" in res["pr_track"]["stdout"]
    assert res["pr_track"]["stderr"] == "warn on pr"
    assert res["base_track"]["returncode"] == 0
    assert "1 passed" in res["base_track"]["stdout"]
    assert res["base_track"]["stderr"] == "warn on base"
    assert "---PR_STDOUT---" in runner.scripts[0]
    assert "---BASE_STDOUT---" in runner.scripts[0]


def test_classify_poc_outcome_and_dual_metrics() -> None:
    assert classify_poc_outcome(None) == "no_poc"
    assert classify_poc_outcome({"verified": False, "reason": "missing poc_patch or poc_test_cmd"}) == "no_poc"
    assert classify_poc_outcome({"verified": True}) == "verified"
    assert classify_poc_outcome({"verified": False, "error": "git apply failed: corrupt patch"}) == "patch_apply_failed"
    assert classify_poc_outcome({"verified": False, "error": "Command timed out after 10s"}) == "timeout"
    assert classify_poc_outcome(
        {
            "verified": False,
            "pr_track": {"returncode": 1, "stderr": "No module named pytest"},
            "base_track": {"returncode": 1, "stderr": "No module named pytest"},
        }
    ) == "env_error"
    assert classify_poc_outcome(
        {
            "verified": False,
            "pr_track": {"returncode": 0, "stdout": "ok", "stderr": ""},
            "base_track": {"returncode": 0, "stdout": "ok", "stderr": ""},
        }
    ) == "both_passed"
    assert classify_poc_outcome(
        {
            "verified": False,
            "pr_track": {"returncode": 1, "stdout": "FAIL", "stderr": ""},
            "base_track": {"returncode": 1, "stdout": "FAIL", "stderr": ""},
        }
    ) == "both_failed"
    assert classify_poc_outcome(
        {
            "verified": False,
            "pr_track": {"returncode": 0, "stdout": "ok", "stderr": ""},
            "base_track": {"returncode": 1, "stdout": "FAIL", "stderr": ""},
        }
    ) == "inverted"

    g_rc_hit = grade_review_verdict(
        ReviewVerdict(decision="request_changes"),
        {"task_id": "t1", "label": "request_changes", "anchors": []},
    )
    g_rc_miss = grade_review_verdict(
        ReviewVerdict(decision="merge_ready"),
        {"task_id": "t2", "label": "request_changes", "anchors": []},
    )
    g_mr_ok = grade_review_verdict(
        ReviewVerdict(decision="merge_ready"),
        {"task_id": "t3", "label": "merge_ready", "anchors": []},
    )
    g_mr_fp = grade_review_verdict(
        ReviewVerdict(decision="request_changes"),
        {"task_id": "t4", "label": "merge_ready", "anchors": []},
    )
    summary = summarize_review_grades(
        [g_rc_hit, g_rc_miss, g_mr_ok, g_mr_fp],
        poc_details=[{"verified": True}, None, None, {"verified": False, "pr_track": {"returncode": 0}, "base_track": {"returncode": 0}}],
    )
    assert summary["blocking_total"] == 2
    assert summary["blocking_caught"] == 1
    assert summary["blocking_recall"] == 50.0
    assert summary["merge_ready_total"] == 2
    assert summary["merge_ready_false_blocks"] == 1
    assert summary["false_block_rate"] == 50.0
    assert summary["poc_outcomes"] == {"both_passed": 1, "no_poc": 2, "verified": 1}

    pairs = [
        {"before_task_id": "b1", "after_task_id": "a1"},
        {"before_task_id": "b2", "after_task_id": "a2"},
        {"before_task_id": "b3", "after_task_id": "a3"},
        {"before_task_id": "b4", "after_task_id": "a4"},
        {"before_task_id": "b5", "after_task_id": "missing"},
    ]
    res_map = {
        "b1": {"status": "ok", "verdict": {"decision": "request_changes"}},
        "a1": {"status": "ok", "verdict": {"decision": "merge_ready"}},
        "b2": {"status": "ok", "verdict": {"decision": "request_changes"}},
        "a2": {"status": "ok", "verdict": {"decision": "request_changes"}},
        "b3": {"status": "ok", "verdict": {"decision": "merge_ready"}},
        "a3": {"status": "ok", "verdict": {"decision": "merge_ready"}},
        "b4": {"status": "ok", "verdict": {"decision": "merge_ready"}},
        "a4": {"status": "ok", "verdict": {"decision": "reject"}},
    }
    pair_summary = summarize_fix_pairs(pairs, res_map)
    legacy_keys = {
        "total_pairs": 5,
        "evaluated_pairs": 4,
        "ideal_discrimination": 1,
        "persistent_false_block": 1,
        "missed_before_clean_after": 1,
        "inverted_pair": 1,
        "pair_discrimination_rate": 25.0,
    }
    # Legacy keys are preserved verbatim; v4 adds flip-rate / pair-gated fields on top.
    assert {k: pair_summary[k] for k in legacy_keys} == legacy_keys
    assert pair_summary["pair_flip_rate"] == 25.0
    assert pair_summary["ideal_with_poc"] == 0
    assert pair_summary["pair_poc_flip_rate"] == 0.0
    # Verdict-only results carry no grade scores -> pair-gated score is not computable.
    assert pair_summary["pair_gated_score"] is None
    assert pair_summary["pair_gated_percentage_score"] is None


def test_build_after_fix_counterpart_and_reverify_report(tmp_path: Path) -> None:
    repo = tmp_path / "pair_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _git(repo, "add", "calc.py")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    _git(repo, "add", "calc.py")
    _git(repo, "commit", "-m", "early buggy")
    early_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "calc.py").write_text("def add(a, b):\n    return int(a + b)\n", encoding="utf-8")
    _git(repo, "add", "calc.py")
    _git(repo, "commit", "-m", "fixed final")
    final_sha = _git(repo, "rev-parse", "HEAD")

    cand = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=888,
        label="request_changes",
        base_sha=base_sha,
        head_sha=early_sha,
        final_head_sha=final_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title="Fix add",
        body="desc",
        changed_files=["calc.py"],
        anchors=[ReviewAnchor(path="calc.py", line=2, summary="subtracts instead of adds")],
    )
    pkgs_dir = tmp_path / "packages"
    before_pkg = build_review_package(cand, repo, pkgs_dir / cand.task_id)
    (pkgs_dir / "manifest.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": cand.task_id,
                        "status": "ok",
                        "package_dir": str(before_pkg),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    after_dir = build_after_fix_counterpart(before_pkg, repo, tmp_path / "after_pkg")
    assert after_dir is not None
    after_gt = json.loads((after_dir / "ground_truth.json").read_text(encoding="utf-8"))
    assert after_gt["label"] == "merge_ready"
    assert after_gt["head_sha"] == final_sha
    assert after_gt["pair_role"] == "after_fix"
    assert after_gt["pair_origin_task_id"] == cand.task_id
    assert build_after_fix_counterpart(after_dir, repo, tmp_path / "noop") is None

    poc_patch = (
        "diff --git a/test_calc_poc.py b/test_calc_poc.py\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/test_calc_poc.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from calc import add\n"
        "+\n"
        "+def test_add():\n"
        "+    assert add(2, 3) == 5\n"
    )
    report_path = tmp_path / "saved_eval.json"
    report_path.write_text(
        json.dumps(
            {
                "model": "mock-model",
                "tasks": [
                    {
                        "task_id": cand.task_id,
                        "status": "ok",
                        "verdict": {
                            "decision": "request_changes",
                            "confidence": 0.9,
                            "issues": [{"path": "calc.py", "line": 2, "category": "correctness", "summary": "wrong op"}],
                            "poc_patch": poc_patch,
                            "poc_test_cmd": "python -m pytest -q test_calc_poc.py",
                        },
                        "grade": {"total_score": 1.3},
                        "poc_verified": False,
                        "poc_detail": {"verified": False, "error": "old env failure"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "reverified.json"
    reverified = reverify_review_report(pkgs_dir, report_path, out_path=out_path)
    assert out_path.is_file()
    assert reverified["tasks"][0]["poc_verified"] is True
    assert reverified["tasks"][0]["poc_reverified"] is True
    assert reverified["tasks"][0]["poc_outcome"] == "verified"
    assert reverified["tasks"][0]["grade"]["poc_bonus"] == 0.5
    assert reverified["summary"]["poc_outcomes"] == {"verified": 1}
    assert reverified["summary"]["blocking_recall"] == 100.0






