"""Offline controls for the release gates, using only synthetic repositories."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from stoiceval_live.engine.review_pipeline import pack_review_candidates
from stoiceval_live.engine.review_release import (
    calibrate_witnesses,
    freeze_review,
    package_digest,
    select_review_tasks,
)
from stoiceval_live.package.review_packager import (
    _scm_compat_version,
    build_after_fix_counterpart,
    build_review_package,
)
from stoiceval_live.runtime.review_grader import (
    ReviewVerdict,
    _direct_pytest,
    _pytest_evidence,
    grade_review_verdict,
    verify_review_poc,
)
from stoiceval_live.runtime.review_smoke import smoke_review_packages
from stoiceval_live.select.review_miner import ReviewAnchor, ReviewSnapshotCandidate
from stoiceval_live.supervision.review_gates import _anchor_excerpt
from stoiceval_live.supervision.review_probe import probe_latent_defects
from stoiceval_live.utils import atomic_write_json


@pytest.fixture
def pair(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def commit(name, version, expression):
        (repo / "calc.py").write_text(
            f"VERSION = {version}\ndef total(items):\n    return {expression}\n"
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=t@example.org",
                "-c",
                "user.name=Test",
                "commit",
                "-qm",
                name,
            ],
            cwd=repo,
            check=True,
        )
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    (repo / "contract.md").write_text("Public totals API\nAn empty total is zero.\n")
    base = commit("base", 1, "sum(items)")
    (repo / "test_calc.py").write_text(
        "from calc import total\ndef test_positive():\n    assert total([1, 2]) == 3\n"
    )
    before = commit("bug", 2, "sum(items) if items else None")
    (repo / "unrelated.py").write_text("UNRELATED = True\n")
    final = commit("fixed", 2, "sum(items)")
    candidate = ReviewSnapshotCandidate(
        "org/repo",
        1,
        "request_changes",
        base,
        before,
        "2026-01-01T01:00:00Z",
        "Updated after review",
        "Root cause was empty list",
        ["calc.py"],
        final_head_sha=final,
        last_edited_at="2026-01-01T12:00:00+08:00",
        anchors=[ReviewAnchor("calc.py", 3, "empty input", blocking=True)],
    )
    monkeypatch.setattr("stoiceval_live.engine.review_pipeline.ensure_bare_repo", lambda *_: repo)
    monkeypatch.setattr("stoiceval_live.engine.review_pipeline.fetch_pr_commits", lambda *_: None)
    packages = tmp_path / "packages"
    data = pack_review_candidates(
        [candidate],
        out_dir=packages,
        repos_cache_dir=tmp_path,
        include_after_fix=True,
    )
    assert data["succeeded"] == 2
    return packages, *(row["task_id"] for row in data["tasks"])


def witness(check="total([]) == 0"):
    return {
        "decision": "request_changes",
        "issues": [{"path": "calc.py", "line": 3, "summary": check}],
        "poc_test_cmd": "python check.py",
        "poc_patch": (
            "diff --git a/check.py b/check.py\nnew file mode 100644\n--- /dev/null\n"
            "+++ b/check.py\n@@ -0,0 +1,2 @@\n+from calc import total, VERSION\n+assert "
            + check
            + "\n"
        ),
    }


def test_snapshot_and_causal_score(pair):
    root, before, after = pair
    package = root / before
    for tid in (before, after):
        blind = root / tid / "blind"
        assert "Root cause" not in (blind / "PR_CONTEXT.md").read_text()
        assert "Updated after" not in (blind / "PR_CONTEXT.md").read_text()
        assert "unrelated" not in (blind / "pr.patch").read_text()
        assert not (blind / "fixed.patch").exists()
    gt = json.loads((package / "ground_truth.json").read_text())
    assert gt["repair"]["source_base_sha"] == gt["effective_base_sha"]
    assert gt["repair"]["kind"] == "same_base_projection_v2"
    for check, expected in (("total([]) == 0", 100), ("VERSION == 1", 0)):
        verdict = ReviewVerdict.from_dict(witness(check))
        detail = verify_review_poc(package, verdict, gt)
        assert detail["behavior_changed"]
        assert detail["causal_verified"] == bool(expected)
        grade = grade_review_verdict(
            verdict, gt, poc_verified=detail["verified"], poc_detail=detail, scoring_version="v5"
        )
        assert grade.normalized_score == expected
        if not expected:
            from stoiceval_live.runtime.review_grader import summarize_review_grades

            assert detail["outcome"] == "persists_after_fix" and detail["witness_binding"]
            assert grade.needs_adjudication and not grade.score_eligible
            assert not grade.poc_bonus and not grade.extra_verified_finding
            summary = summarize_review_grades([grade])
            assert summary["count"] == 0 and summary["percentage_score"] is None
            assert summary["adjudication_queue"] == [
                {"task_id": before, "reason": "possible_independent_regression"}
            ]
        if expected == 100:
            for other, receipt in [
                (ReviewVerdict.from_dict(witness("VERSION == 1")), detail),
                (verdict, {**detail, "fixed_track": {"returncode": 1}}),
                (verdict, {**detail, "pr_track": None}),
                (
                    verdict,
                    {
                        "verified": True,
                        "causal_verified": True,
                        "fixed_sha256": detail["fixed_sha256"],
                    },
                ),
            ]:
                stale = grade_review_verdict(
                    other, gt, poc_verified=True, poc_detail=receipt, scoring_version="v5"
                )
                assert stale.needs_adjudication and not stale.score_eligible and not stale.poc_bonus
    assert not grade_review_verdict(
        verdict, gt, poc_verified=True, scoring_version="v5"
    ).score_eligible


def test_offline_reverification_cannot_inherit_or_reinstate_a_disputed_official_result(
    pair, tmp_path, monkeypatch
):
    from stoiceval_live.engine import review_pipeline

    root, before, _ = pair
    selected = [{"task_id": before, "package_dir": str(root / before)}]
    monkeypatch.setattr(review_pipeline, "select_review_tasks", lambda *args, **kwargs: (selected, [], "frozen"))
    report = {
        "release_id": "frozen", "official": True, "scoring_version": "v5",
        "tasks": [{"task_id": before, "verdict": witness("VERSION == 1"), "status": "ok"}],
    }
    source = tmp_path / "saved.json"
    source.write_text(json.dumps(report))
    result = review_pipeline.reverify_review_report(root, source, scoring_version="v5")
    assert result["tasks"][0]["poc_outcome"] == "persists_after_fix"
    assert not result["official"] and result["summary"]["percentage_score"] is None
    result["tasks"][0]["verdict"] = witness()
    source.write_text(json.dumps(result))
    different = review_pipeline.reverify_review_report(root, source, scoring_version="v5")
    assert not different["official"] and different["summary"]["count"] == 0
    assert different["tasks"][0]["grade"]["adjudication_reason"] == "inconsistent_replay"


def test_direct_pytest_checks_real_assertions_and_exact_cases(pair):
    root, before, _ = pair
    folder = root / before
    gt = json.loads((folder / "ground_truth.json").read_text())
    command = "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q test_witness.py"
    assert _direct_pytest(command)
    assert not _direct_pytest(command + " && echo done")
    assert not _direct_pytest("python check.py")
    for parameter, expected in [("1", "verified"), ("VERSION", "control_error")]:
        verdict = ReviewVerdict.from_dict(
            {
                **witness(),
                "poc_test_cmd": command,
                "poc_patch": (
                    "diff --git a/test_witness.py b/test_witness.py\nnew file mode 100644\n"
                    "--- /dev/null\n+++ b/test_witness.py\n@@ -0,0 +1,5 @@\n"
                    "+import pytest\n+from calc import total, VERSION\n"
                    f"+@pytest.mark.parametrize('case', [{parameter}])\n"
                    "+def test_value(case):\n"
                    "+    assert total([]) == 0, 'No module named is just a message'\n"
                ),
            }
        )
        result = verify_review_poc(folder, verdict, gt)
        assert result["outcome"] == expected
        assert result["pr_track"]["pytest_result"]["failures"] == 1
        assert result["verified"] == (expected == "verified")


@pytest.mark.parametrize(
    "failure",
    [
        '<error message="setup"/>',
        "<skipped/>",
        '<failure message="ImportError: missing"/>',
    ],
)
def test_junit_non_assertion_failures_never_validate(tmp_path, failure):
    path = tmp_path / "poc.xml"
    path.write_text(f'<testsuite><testcase name="test">{failure}</testcase></testsuite>')
    assert not _pytest_evidence(path, 1)["valid"]


def projected_history(
    tmp_path: Path,
    early: str,
    final: str,
    line: int,
    *,
    main: str | None = None,
    support: dict[str, dict[str, str]] | None = None,
) -> tuple[Path, dict]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.email=t@example.org", "-c", "user.name=Test", *args],
            cwd=repo,
            text=True,
        ).strip()

    def snapshot(code, note, parent=None):
        (repo / "calc.py").write_text(code)
        (repo / "notes").write_text(note)
        git("add", "calc.py", "notes")
        args = ["-p", parent] if parent else []
        return git("commit-tree", git("write-tree"), *args, "-m", note)

    git("init", "-q")
    base = snapshot("value = 0\n", "base")
    before = snapshot(early, "before", base)
    updated = snapshot(main, "main", base) if main is not None else base
    after = snapshot(final, "after", updated)
    candidate = ReviewSnapshotCandidate(
        "org/test",
        3,
        "request_changes",
        updated,
        before,
        "2026-01-02T00:00:00Z",
        "Candidate",
        "Change",
        ["calc.py"],
        final_head_sha=after,
        anchors=[ReviewAnchor("calc.py", line, "regression", blocking=True)],
        repair_support=support or {},
    )
    folder = build_review_package(candidate, repo, tmp_path / "before")
    return folder, json.loads((folder / "ground_truth.json").read_text())


def test_upstream_edit_is_not_a_pr_repair(tmp_path):
    folder, gt = projected_history(
        tmp_path,
        "value = -1\n",
        "value = 2\n",
        1,
        main="value = 2\n",
    )
    assert gt["repair_unavailable"] == "no_final_pr_change_on_anchor_paths"
    assert gt["anchors"][0]["addressed_by_code"] is None
    assert not (folder / "fixed.patch").exists()
    assert build_after_fix_counterpart(folder, tmp_path / "repo", tmp_path / "after") is None


def test_projection_does_not_move_insertions_after_dropping_unrelated_hunks(tmp_path):
    prefix = "".join(f"row_{index} = {index}\n" for index in range(18))
    early = prefix + "def total(values):\n    return sum(values)\n"
    target = "unrelated = True\n" * 30 + early.replace(
        "    return", "    if not values: return 0\n    return"
    )
    folder, gt = projected_history(tmp_path, early, target, 20)
    assert "repair" in gt
    diff = (folder / "fixed.patch").read_text()
    assert "unrelated" not in diff
    assert "+def total(values):\n+    if not values: return 0\n+    return sum(values)" in diff


def test_incomplete_syntax_is_not_an_after_fix_control(tmp_path):
    early = "values = []\n" + "\n" * 12 + "result = 1\n"
    target = "values = [\n" + "\n" * 12 + "]\nresult = 1\n"
    folder, gt = projected_history(tmp_path, early, target, 1)
    assert gt["repair_unavailable"] == "invalid_projected_python"
    assert not (folder / "fixed.patch").exists()


def test_hoisted_import_is_kept_without_unrelated_changes(tmp_path):
    gap = "".join(f"row_{index} = {index}\n" for index in range(16))
    early = gap + "def total(items):\n    import math\n    return math.ceil(sum(items))\n"
    final = "import math\n" + gap + "def total(items):\n    return math.floor(sum(items))\n"
    folder, gt = projected_history(tmp_path, early, final, 19)
    assert "repair" in gt
    fixed = (folder / "fixed.patch").read_text()
    assert "+import math\n" in fixed and "+    return math.floor" in fixed


def test_scm_version_cannot_come_from_the_future(tmp_path):
    _, gt = projected_history(tmp_path, "value = 1\n", "value = 2\n", 1)
    repo = tmp_path / "repo"
    base = gt["effective_base_sha"]
    subprocess.run(["git", "tag", "v7.2.1.dev0", base], cwd=repo, check=True)
    tag = _scm_compat_version(repo, base, "2099-01-01T00:00:00Z")
    assert tag == ("7.2.1.dev0", (7, 2, 1, "dev0"), "ancestor_tag")
    assert _scm_compat_version(repo, base, "1970-01-01T00:00:00Z")[2] == "unverified_fallback"


@pytest.mark.parametrize(
    ("support", "reason"),
    [
        ({"other.py": {"1": "helper"}}, "invalid_support_scope"),
        ({"calc.py": {"88": "helper"}}, "unknown_support_hunk"),
        ({"calc.py": {"1": ""}}, "invalid_support_scope"),
    ],
)
def test_repair_support_must_be_attributable(tmp_path, support, reason):
    folder, gt = projected_history(tmp_path, "value = 1\n", "value = 2\n", 1, support=support)
    assert gt["repair_unavailable"] == reason and not (folder / "fixed.patch").exists()


def test_declared_support_requires_a_separate_review(tmp_path):
    gap = "\n" * 18
    folder, gt = projected_history(
        tmp_path,
        "scale = 1\n" + gap + "result = 0\n",
        "scale = 2\n" + gap + "result = scale\n",
        20,
        support={"calc.py": {"1": "scale is referenced by result"}},
    )
    assert "+scale = 2" in (folder / "fixed.patch").read_text()
    entry = {"task_id": gt["task_id"], "package_dir": str(folder), "status": "ok"}
    atomic_write_json(tmp_path / "manifest.json", {"tasks": [entry]})
    spec = tmp_path / "witness.json"
    atomic_write_json(
        spec,
        {
            "tasks": [
                {
                    "task_id": gt["task_id"],
                    "defect_id": "scale",
                    "source": "API",
                    "contract": "scale must be applied",
                    **witness(),
                }
            ]
        },
    )
    assert calibrate_witnesses(tmp_path, spec)["tasks"][0]["reason"] == "support_not_reviewed"


def test_probe_errors_and_quarantine_never_promote_mate(pair, tmp_path):
    packages, before, after = pair
    out = tmp_path / "probe.json"
    for result in [
        {"status": "error", "error": "timeout"},
        {"status": "ok", "verdict": witness(), "poc_detail": {"error": "environment"}},
        {"status": "ok", "verdict": witness(), "poc_detail": {"verified": True}},
    ]:
        report = probe_latent_defects(
            packages, model="test", api_base="", runner=lambda *_args, **_kw: result, out_path=out
        )
        assert report["approved_task_ids"] == [before]
        tasks, pairs, _ = select_review_tasks(packages, out)
        assert not pairs and [row["task_id"] for row in tasks] == [before]
        with pytest.raises(ValueError, match="require-pairs"):
            select_review_tasks(packages, out, require_pairs=True)


def test_freeze_requires_matching_evidence_and_detects_changes(pair, tmp_path):
    root, before, after = pair
    release = tmp_path / "frozen"
    approval = tmp_path / "approval.json"
    probe = tmp_path / "probe.json"
    spec = tmp_path / "witness.json"
    evidence = tmp_path / "evidence.json"
    atomic_write_json(
        approval,
        {
            "approved_task_ids": [before, after],
            "tasks": [
                {
                    "task_id": tid,
                    "package_digest": package_digest(root / tid),
                    "status": "ok",
                    "decision": "accept",
                }
                for tid in (before, after)
            ],
        },
    )
    probe_latent_defects(
        root,
        model="test",
        api_base="",
        out_path=probe,
        runner=lambda *_args, **_kw: {"status": "ok", "verdict": {"decision": "merge_ready"}},
    )
    assert not freeze_review(root, approval, probe, tmp_path / "no_smoke")["total"]
    assert smoke_review_packages(root)["counts"] == {"ok": 2}
    assert freeze_review(root, approval, probe, tmp_path / "no_defect")["total"] == 0
    atomic_write_json(
        spec,
        {
            "tasks": [
                {
                    "task_id": before,
                    "defect_id": "total",
                    "source": "contract.md:2",
                    "source_excerpt": "An empty total is zero.",
                    "contract": "empty sum is zero",
                    **witness(),
                }
            ]
        },
    )
    atomic_write_json(evidence, calibrate_witnesses(root, spec))
    mismatch = json.loads(spec.read_text())
    mismatch["tasks"][0]["source"] = "contract.md:1"
    bad_source = tmp_path / "bad-source.json"
    atomic_write_json(bad_source, mismatch)
    assert (
        calibrate_witnesses(root, bad_source)["tasks"][0]["reason"] == "unverified_contract_source"
    )
    altered = json.loads(evidence.read_text())
    altered["tasks"][0]["contract"] = "a different contract"
    atomic_write_json(bad_source, altered)
    assert not freeze_review(root, approval, probe, tmp_path / "altered", bad_source)["total"]
    stale = freeze_review(
        root, approval, probe, tmp_path / "too_old", evidence, since="2026-01-01T01:00:00Z"
    )
    assert stale["total"] == 0 and {row["reason"] for row in stale["excluded"]} == {
        "outside_time_holdout"
    }
    manifest = freeze_review(root, approval, probe, release, evidence)
    assert manifest["total"] == 2
    assert json.loads((release / before / "evidence.json").read_text())["meta_evaluation"]["passed"]
    assert len(json.loads((release / "behaviors.json").read_text())["records"]) == 2
    smoke_path = root / after / "env_smoke.json"
    smoke = json.loads(smoke_path.read_text())
    atomic_write_json(smoke_path, {**smoke, "checks_digest": "different cases"})
    drifted = freeze_review(root, approval, probe, tmp_path / "mismatched", evidence)
    assert not drifted["total"]
    assert {row["reason"] for row in drifted["excluded"]} == {"different_smoke_controls"}
    atomic_write_json(smoke_path, smoke)
    assert select_review_tasks(release, require_pairs=True)[2] == manifest["release_id"]
    (root / before / "blind/pr.patch").write_text("draft changed")
    assert select_review_tasks(release)[2] == manifest["release_id"]
    assert freeze_review(root, approval, probe, tmp_path / "stale", evidence)["total"] == 0
    (release / after / "blind/pr.patch").write_text("tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        select_review_tasks(release)


def test_label_review_selects_anchor_outside_prefix():
    patch = (
        "diff --git a/z b/z\n"
        + "junk\n" * 3000
        + "diff --git a/app b/app\n@@ -7,1 +7,1 @@\n-before\n+repair\n"
    )
    excerpt = _anchor_excerpt(patch, [{"path": "app", "line": 7}], post=True)
    assert "+repair" in excerpt and "junk" not in excerpt
