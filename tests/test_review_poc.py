"""Protocol tests with real Git application and Python test execution."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.engine.review_pipeline import (
    REVIEW_VERDICT_SCHEMA,
    build_blind_review_prompt,
    get_blind_pr_synthesizer_instructions,
    review_pr_package_multi_agent,
)
from stoiceval_live.runtime.review_grader import (
    ReviewVerdict,
    _apply_patch_text,
    grade_review_verdict,
    verify_review_poc,
)
from stoiceval_live.runtime.review_poc import file_witness
from stoiceval_live.utils import sha256_file


def submission():
    return {
        "decision": "request_changes",
        "confidence": 0.9,
        "issues": [{"path": "calc.py", "line": 1, "summary": "Empty input returns None"}],
        "poc_patch": "",
        "poc_test_cmd": "",
        "poc_file": {
            "path": "tests/test_empty.py",
            "content": "from calc import total\n\ndef test_empty():\n    assert total([]) == 0",
            "test_node": "test_empty",
        },
    }


def test_file_protocol_round_trip_and_prompts():
    for prompt in (
        build_blind_review_prompt(),
        get_blind_pr_synthesizer_instructions(),
        get_blind_pr_synthesizer_instructions("zh"),
    ):
        assert "poc_file" in prompt and "poc_patch" in prompt
    assert "poc_file" in REVIEW_VERDICT_SCHEMA["required"]
    v = ReviewVerdict.from_dict(submission())
    assert v.poc_test_cmd == "python -m pytest -q tests/test_empty.py::test_empty"
    assert "@@ -0,0 +1,4 @@" in v.poc_patch
    assert ReviewVerdict.from_dict(json.loads(json.dumps(asdict(v)))) == v
    with pytest.raises(ValueError, match="combined"):
        ReviewVerdict.from_dict({**asdict(v), "poc_test_cmd": "other"})
    with pytest.raises(ValueError, match="combined"):
        ReviewVerdict.from_dict({**submission(), "poc_patch": v.poc_patch})
    legacy = ReviewVerdict.from_dict({"decision": "merge_ready"})
    assert legacy.poc_file is None and not legacy.poc_patch


@pytest.mark.parametrize(
    "bad",
    [
        {"path": "../test_x.py"},
        {"path": "/test_x.py"},
        {"path": ".git/test_x.py"},
        {"path": "a//test_x.py"},
        {"path": "test_a.py;true"},
        {"path": "conftest.py"},
        {"test_node": "-h"},
        {"test_node": "test_x; true"},
        {"content": "  "},
        {"content": "x\0"},
        {"content": "x\ry"},
        {"command": "pytest"},
    ],
)
def test_invalid_file_spec(bad):
    with pytest.raises(ValueError):
        file_witness({**submission()["poc_file"], **bad})


def test_file_collision_and_strict_diff(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    repo = tmp_path / "nested"
    repo.mkdir()
    patch, _ = file_witness({"path": "test_x.py", "content": "line1\r\n\r\nline3\r\n"})
    with pytest.raises(RuntimeError, match="git apply failed"):
        _apply_patch_text(repo, patch.replace("+1,3", "+1,7"))
    assert not (repo / "test_x.py").exists()
    _apply_patch_text(repo, patch)
    with pytest.raises(RuntimeError, match="git apply failed"):
        _apply_patch_text(repo, patch)
    assert (repo / "test_x.py").read_bytes() == b"line1\n\nline3\n"
    (repo / "tests").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(RuntimeError, match="git apply failed"):
        _apply_patch_text(repo, ReviewVerdict.from_dict(submission()).poc_patch)
    assert not (tmp_path / "test_empty.py").exists()


def test_file_and_strict_diff_share_three_state_receipt(tmp_path: Path):
    blind = tmp_path / "blind"
    blind.mkdir()
    (tmp_path / "calc.py").write_text("def total(xs): return sum(xs)\n")
    with tarfile.open(blind / "base.tar.gz", "w:gz") as archive:
        archive.add(tmp_path / "calc.py", arcname="calc.py")
    header = "--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-def total(xs): return sum(xs)\n"
    (blind / "pr.patch").write_text(header + "+def total(xs): return sum(xs) if xs else None\n")
    (tmp_path / "fixed.patch").write_text(header + "+def total(xs): return sum(xs, 0)\n")
    gt = {
        "task_id": "demo",
        "label": "request_changes",
        "effective_base_sha": "base",
        "head_sha": "pr",
        "anchors": [{"path": "calc.py", "line": 1}],
        "repair": {
            "kind": "same_base_projection_v2",
            "base_sha": "base",
            "sha256": sha256_file(tmp_path / "fixed.patch"),
            "base_archive_sha256": sha256_file(blind / "base.tar.gz"),
            "proposal_sha256": sha256_file(blind / "pr.patch"),
        },
    }
    (blind / "PR_CONTEXT.md").write_text("An empty sum is zero.")
    provider = CallableLLMProvider(lambda *_: submission())
    v, _ = review_pr_package_multi_agent(
        tmp_path, llm=provider, model="offline", review_depth="quick"
    )
    assert "poc_file" in provider.calls[0]["instructions"] and v.poc_file
    legacy = ReviewVerdict.from_dict({**asdict(v), "poc_file": None})
    receipts = []
    for verdict in (v, legacy):
        result = verify_review_poc(tmp_path, verdict, gt)
        assert result["verified"] and result["causal_verified"], result
        assert [result[k + "_track"]["returncode"] for k in ("base", "pr", "fixed")] == [0, 1, 0]
        grade = grade_review_verdict(
            verdict, gt, scoring_version="v5", poc_verified=True, poc_detail=result
        )
        assert grade.poc_verified
        receipts.append(result["witness_binding"])
    assert receipts[0] == receipts[1]
