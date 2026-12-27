"""End-to-end controls for finding-level scoring without live models."""

import json
from pathlib import Path
import os
import sys
import tarfile

import pytest

from stoiceval_live.cli import main
from stoiceval_live.engine.review_release import package_digest
from stoiceval_live.runtime.review_grader import ReviewVerdict, verify_review_poc
from stoiceval_live.runtime.review_v6 import finding_cases, grade_findings
from stoiceval_live.utils import sha256_file


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    package = tmp_path / "sum"
    blind = package / "blind"
    blind.mkdir(parents=True)
    (blind / "PR_CONTEXT.md").write_text("Empty sum is zero.")
    base = tmp_path / "calc.py"
    base.write_text("def total(xs):\n    return sum(xs)\n")
    with tarfile.open(blind / "base.tar.gz", "w:gz") as archive:
        archive.add(base, arcname="calc.py")
    diff = "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def total(xs):\n-    return sum(xs)\n"
    (blind / "pr.patch").write_text(diff + "+    return sum(xs) if xs else None\n")
    (package / "fixed.patch").write_text(diff + "+    return sum(xs, 0)\n")
    gt = {
        "task_id": "sum",
        "effective_base_sha": "base",
        "head_sha": "head",
        "label": "request_changes",
        "anchors": [{"path": "calc.py", "line": 2}],
        "repair": {
            "kind": "same_base_projection_v2",
            "base_sha": "base",
            "base_archive_sha256": sha256_file(blind / "base.tar.gz"),
            "proposal_sha256": sha256_file(blind / "pr.patch"),
            "sha256": sha256_file(package / "fixed.patch"),
        },
    }
    (package / "ground_truth.json").write_text(json.dumps(gt))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "sum",
                        "label": "request_changes",
                        "status": "ok",
                        "package_dir": str(package),
                    }
                ]
            }
        )
    )
    answer = {
        "decision": "request_changes",
        "issues": [{"path": "calc.py", "line": 2, "summary": "Empty input hits else None"}],
        "poc_patch": (
            "--- /dev/null\n+++ b/test_sum.py\n@@ -0,0 +1,5 @@\n+from calc import total\n"
            "+def test_empty():\n+    assert total([]) == 0\n"
            "+def test_nonempty():\n+    assert total([1]) == 1\n"
        ),
        "poc_test_cmd": "python -m pytest -q test_sum.py",
    }
    detail = verify_review_poc(package, ReviewVerdict.from_dict(answer), gt)
    assert detail["causal_verified"], detail
    vote = {
        "status": "known",
        "defect_id": "empty",
        "claim": "Empty input",
        "reason": "Empty sum became None",
        "contract_evidence": "PR_CONTEXT.md:1",
        "cause_evidence": "calc.py:2 branches on xs",
        "impact": True,
        "location": True,
        "root": "exact",
        "poc": {
            "match": "supports",
            "case": ["test_sum", "test_empty"],
            "assertion": "assert total([]) == 0",
        },
    }
    return gt, answer, detail, vote, package_digest(package)


def score(sample, judgments, targets=None):
    gt, answer, detail, _, digest = sample
    targets = targets or {"empty": "Empty sum is zero"}
    cases = finding_cases(gt, answer, detail, targets, package_digest=digest)
    return grade_findings(
        gt,
        answer,
        targets=targets,
        package_digest=digest,
        poc_detail=detail,
        ballots={case["case_id"]: vote for case, vote in zip(cases, judgments)},
    )


def test_duplicate_noise_and_semantics(sample):
    _, answer, _, vote, _ = sample
    assert score(sample, [[vote]])["normalized_score"] == 100
    for root, expected in (("partial", 0.875), ("symptom", 0.75), ("contradicted", 0.5)):
        result = score(sample, [[dict(vote, root=root)]])
        assert result["quality"] == expected
        assert result["normalized_score"] == expected * 100
    assert score(sample, [[dict(vote, poc={"match": "mismatch"})]])["quality"] == 0.4
    answer["issues"].append(answer["issues"][0].copy())
    assert score(sample, [[vote], [vote]])["redundant"] == 1
    assert score(sample, [[vote]])["normalized_score"] is None
    false = []
    for i in range(9):
        claim = f"Wrong claim {i}"
        answer["issues"].append({"path": "calc.py", "line": 2, "summary": claim})
        false.append(
            [dict(status="refuted", defect_id=str(i), reason="nonempty returns sum", claim=claim)]
        )
    result = score(sample, [[vote], [vote], *false])
    assert result["normalized_score"] == 18.18
    assert (result["precision"], result["recall"]) == (0.1, 1)
    answer["issues"][0]["summary"] = "Nonempty input hits else None"
    with pytest.raises(ValueError, match="quote"):
        score(sample, [[vote]])


def test_evidence_binding_and_new_defects(sample):
    gt, answer, detail, vote, digest = sample
    targets = {"empty": "empty input", "other": "second target"}
    assert score(sample, [[vote]], targets)["normalized_score"] == 66.67
    novel = dict(
        status="novel",
        defect_id="third",
        claim="Empty input",
        reason="new",
        confirmation="review-3",
    )
    result = score(sample, [[vote, novel]], targets)
    assert result["confirmed_novel"] == ["third"] and result["recall"] == 0.5
    assert score(sample, [[dict(status="pending", reason="uncertain")]])["pending_bounds"] == [
        0,
        100,
    ]
    with pytest.raises(ValueError, match="failing test"):
        score(sample, [[dict(vote, poc=dict(vote["poc"], case=["test_sum", "test_nonempty"]))]])
    with pytest.raises(ValueError, match="failing test"):
        score(sample, [[dict(vote, poc=dict(vote["poc"], assertion="assert total([1]) == 1"))]])
    with pytest.raises(ValueError, match="assertion"):
        score(sample, [[dict(vote, poc=dict(vote["poc"], assertion="assert missing"))]])
    answer["poc_test_cmd"] += " -x"
    with pytest.raises(ValueError, match="three-state"):
        score(sample, [[vote]])
    with pytest.raises(ValueError, match="Stale"):
        grade_findings(
            gt,
            answer,
            targets=targets,
            package_digest=digest,
            poc_detail=detail,
            ballots={"other": [vote]},
        )


def test_archive_cli(sample, tmp_path):
    gt, answer, detail, vote, digest = sample
    raw = tmp_path / "report.json"
    target = tmp_path / "targets.json"
    target.write_text(
        json.dumps({"sum": {"package_digest": digest, "targets": {"empty": "Empty sum is zero"}}})
    )
    raw.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "sum",
                        "status": "ok",
                        "verdict": answer,
                        "poc_detail": detail,
                        "poc_verified": True,
                        "grade": {"normalized_score": 17},
                    }
                ]
            }
        )
    )
    original = raw.read_bytes()
    args = [
        "review-v6",
        "--packages",
        str(tmp_path),
        "--report",
        str(raw),
        "--targets",
        str(target),
    ]
    queue = tmp_path / "queue"
    assert main(args + ["--out", str(queue)]) == 0
    cases = json.loads((queue / "cases.json").read_text())
    (key,) = cases
    votes = tmp_path / "votes.json"
    votes.write_text(json.dumps({key: [vote]}))
    results = tmp_path / "results"
    args += ["--out", str(results), "--ballots", str(votes)]
    assert main(args) == 0
    row = json.loads((results / "scores.json").read_text())["tasks"][0]
    assert row["v6"]["normalized_score"] == 100 and row["original_grade"]["normalized_score"] == 17
    with pytest.raises(FileExistsError):
        main(args)
    assert raw.read_bytes() == original


def test_held_evidence_and_clean_decision(sample):
    gt, answer, detail, vote, digest = sample
    detail.pop("fixed_track")
    with pytest.raises(ValueError, match="three-state"):
        score(sample, [[vote]])
    detail["control_failure"] = "persists_after_fix"
    assert score(sample, [[dict(vote, poc={"match": "missing"})]])["normalized_score"] is None
    clean = grade_findings(
        dict(gt, label="merge_ready"), answer, targets={}, ballots={}, package_digest=digest
    )
    assert clean["false_block_by_label"] and clean["normalized_score"] is None
    assert clean["pending"] == 1 and clean["precision"] is None
    grade = grade_findings(
        gt,
        dict(answer, issues=[], decision="merge_ready"),
        targets={"empty": "Empty sum"},
        ballots={},
        package_digest=digest,
    )
    assert grade["normalized_score"] == 0 and grade["precision"] is None
    assert not grade["decision_match"] and grade["recall"] == 0
