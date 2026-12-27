"""End-to-end offline tests for PitfallMemoryStore and LiveEvalPipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.adapters.solver import FunctionSolverAdapter
from stoiceval_live.config import EngineConfig
from stoiceval_live.engine.pipeline import CalibrationFailure, LiveEvalPipeline
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.packager import (
    build_task_package,
    export_blind_release,
    export_harbor_task,
)
from stoiceval_live.runtime.verifier import LocalPytestVerifier
from stoiceval_live.utils import atomic_write_json


def _create_mini_pr_task(tmp_path: Path) -> Path:
    """Create a real local git repository with a base commit and a bug-fix merge commit."""
    repo = tmp_path / "upstream_repo"
    repo.mkdir()
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    (repo / "src" / "calc" / "__init__.py").write_text(
        "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
        "    if value < 0:\n"
        "        return 0.0\n"
        "    return value\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from calc import clamp_rate\n\n"
        "def test_negative_clamped():\n"
        "    assert clamp_rate(-5.0) == 0.0\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("-c", "user.name=Dev", "-c", "user.email=dev@example.com", "commit", "-qm", "base")
    base_sha = git("rev-parse", "HEAD")

    # Bug-fix commit: enforce max_rate upper bound and reject NaN
    (repo / "src" / "calc" / "__init__.py").write_text(
        "import math\n\n"
        "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
        "    if math.isnan(value):\n"
        "        raise ValueError('value must not be NaN')\n"
        "    if value < 0:\n"
        "        return 0.0\n"
        "    if value > max_rate:\n"
        "        return max_rate\n"
        "    return value\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "import pytest\n"
        "from calc import clamp_rate\n\n"
        "def test_negative_clamped():\n"
        "    assert clamp_rate(-5.0) == 0.0\n\n"
        "def test_upper_bound_and_nan():\n"
        "    assert clamp_rate(25.0, max_rate=10.0) == 10.0\n"
        "    with pytest.raises(ValueError):\n"
        "        clamp_rate(float('nan'))\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("-c", "user.name=Dev", "-c", "user.email=dev@example.com", "commit", "-qm", "fix clamp")
    merge_sha = git("rev-parse", "HEAD")

    task_dir = tmp_path / "pkg" / "calc-1"
    task_dir.mkdir(parents=True)
    atomic_write_json(
        task_dir / "source.json",
        {
            "repo": "acme/calc",
            "number": 1,
            "pr": "https://github.com/acme/calc/pull/1",
            "base_commit": base_sha,
            "merge_commit": merge_sha,
            "source_glob": "src/calc/**",
            "source_paths": ["src/calc/__init__.py"],
            "test_paths": ["tests/test_calc.py"],
            "python_roots": ["src"],
            "f2p_checks": ["tests/test_calc.py::test_upper_bound_and_nan"],
            "p2p_checks": ["tests/test_calc.py::test_negative_clamped"],
            "checks": [
                "tests/test_calc.py::test_upper_bound_and_nan",
                "tests/test_calc.py::test_negative_clamped",
            ],
            "timeout_sec": 60,
        },
    )
    (task_dir / "instruction.md").write_text(
        "Fix clamp_rate upper bound handling.\n", encoding="utf-8"
    )
    build_task_package(task_dir, repo)
    return task_dir


def test_calibrate_real_alternative_and_mutants(tmp_path, monkeypatch):
    monkeypatch.delenv("STOICEVAL_STRICT_MUTANT", raising=False)
    assert EngineConfig.from_env().strict_mutant
    task = _create_mini_pr_task(tmp_path)
    out = tmp_path / "audit"
    out.mkdir()
    pipe = LiveEvalPipeline(
        config=EngineConfig(enable_redteam=False), llm=CallableLLMProvider(lambda *_: {})
    )
    reference = (task / "reference.patch").read_text()
    # Equivalent public behavior, distinct implementation and error text.
    alt = reference.replace("if math.isnan(value):", "if value != value:").replace(
        "value must not be NaN", "NaN rejected"
    )
    assert alt != reference
    (task / "alternative-comparison.patch").write_text(alt)
    (task / "mutant.patch").write_text(reference.replace("if math.isnan(value):", "if False:"))
    (task / "mutant-negative.patch").write_text(
        reference.replace("if value < 0:", "if value < -10:").replace(
            "     if value < -10:", "-    if value < 0:\n+    if value < -10:"
        )
    )
    ev = pipe.calibrate_task(task, out)
    controls = ev["controls"]
    assert controls["alternative-comparison"]["outcome"] == "accepted"
    assert controls["mutant"]["caught_by"] == "f2p"
    assert controls["mutant-negative"]["caught_by"] == "p2p"
    assert ev["control_summary"]["alternatives_passed"] == 1
    assert ev["control_summary"]["mutants_detected"] == 2
    assert pipe.calibrate_task(task, out) == ev
    receipt = out / "calibration.json"
    original = receipt.read_bytes()
    changed = json.loads(original)
    changed["controls"]["mutant"]["outcome"] = "survived"
    atomic_write_json(receipt, changed)
    with pytest.raises(ValueError, match="checksum"):
        pipe.calibrate_task(task, out)
    receipt.write_bytes(original)
    (out / "alternative-comparison.log").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        pipe.calibrate_task(task, out)


def test_surviving_mutant_and_failed_alternative_block_calibration(tmp_path):
    task = _create_mini_pr_task(tmp_path)
    out = tmp_path / "audit"
    out.mkdir()
    reference = (task / "reference.patch").read_text()
    pipe = LiveEvalPipeline(
        config=EngineConfig(enable_redteam=False), llm=CallableLLMProvider(lambda *_: {})
    )
    (task / "mutant.patch").write_text(reference.replace("if value > max_rate:", "if value == 25:"))
    (task / "alternative-claimed.patch").write_text(
        reference.replace("if math.isnan(value):", "if False:")
    )
    with pytest.raises(CalibrationFailure, match="control"):
        pipe.calibrate_task(task, out)
    evidence = json.loads((out / "failed-calibration.json").read_text())
    assert evidence["controls"]["mutant"]["outcome"] == "survived"
    assert evidence["controls"]["alternative-claimed"]["outcome"] == "rejected"
    assert not (out / "calibration.json").exists()


def test_mutant_patch_errors_are_not_test_detections(tmp_path):
    task = _create_mini_pr_task(tmp_path)
    (task / "mutant.patch").write_text("bad patch")
    pipe = LiveEvalPipeline(
        config=EngineConfig(enable_redteam=False), llm=CallableLLMProvider(lambda *_: {})
    )
    with pytest.raises(CalibrationFailure, match="control"):
        pipe.calibrate_task(task, tmp_path)
    ev = json.loads((tmp_path / "failed-calibration.json").read_text())
    assert ev["controls"]["mutant"]["outcome"] == "invalid_control"
    assert ev["control_summary"]["mutants_detected"] == 0


def test_coding_audit_cli_preserves_inputs_and_reports_missing_coverage(tmp_path):
    from stoiceval_live.cli import main
    from stoiceval_live.utils import task_fingerprint

    task = _create_mini_pr_task(tmp_path)
    digest = task_fingerprint(task)
    out = tmp_path / "audit"
    alt = tmp_path / "alternative.patch"
    alt.write_text(
        (task / "reference.patch").read_text().replace("math.isnan(value)", "value != value")
    )
    args = ["coding-audit", "--task-dir", str(task), "--out", str(out), "--alternative", str(alt)]
    assert main(args) == 0
    record = json.loads((out / "summary.json").read_text())
    assert record["controls"]["alternatives_passed"] == 1 and record["controls"]["mutants"] == 0
    assert record["coverage"] == "PARTIAL" and record["status"] == "PASS"
    with pytest.raises(FileExistsError):
        main(args)
    with pytest.raises(ValueError, match="outside"):
        main(["coding-audit", "--task-dir", str(task), "--out", str(task / "nested")])
    assert task_fingerprint(task) == digest


def test_advisory_survivor_never_enters_official_scores_or_strict_cache(tmp_path):
    task = _create_mini_pr_task(tmp_path)
    ref = (task / "reference.patch").read_text()
    (task / "mutant.patch").write_text(ref.replace("if value > max_rate:", "if value == 25:"))
    config = EngineConfig(
        enable_authoring=False,
        enable_precalibrate=False,
        enable_blind_probe=False,
        enable_redteam=False,
        strict_mutant=False,
    )

    def accept(*_args):
        return {
            "decision": "accept",
            "findings": ["Diagnostic only"],
            "improvements": [],
            "revised_instruction": None,
        }

    pipe = LiveEvalPipeline(config=config, llm=CallableLLMProvider(accept))
    work = tmp_path / "work"
    row = pipe.process_task(task, work, prepare_only=True)
    assert row["status"] == "approved" and not row["score_eligible"]
    assert row["control_summary"]["needs_review"] == ["mutant"]
    config.strict_mutant = True
    with pytest.raises(CalibrationFailure, match="control"):
        pipe.process_task(task, work, prepare_only=True)


def test_coding_audit_repair_adds_a_check_and_preserves_original(tmp_path):
    from stoiceval_live.cli import main
    from stoiceval_live.package.packager import amend_checks
    from stoiceval_live.utils import task_fingerprint

    task = _create_mini_pr_task(tmp_path)
    original = task_fingerprint(task)
    ref = (task / "reference.patch").read_text()
    mutant, alternative = tmp_path / "wrong.patch", tmp_path / "valid.patch"
    mutant.write_text(ref.replace("if value > max_rate:", "if value == 25:"))
    alternative.write_text(ref.replace("if math.isnan(value):", "if value != value:"))
    extra = tmp_path / "checks" / task.name / "checks.py"
    extra.parent.mkdir(parents=True)
    extra.write_text(
        "from calc import clamp_rate\ndef test_cap():\n    assert clamp_rate(11) == 10\n"
    )
    raw, repaired = tmp_path / "raw", tmp_path / "repaired"
    common = [
        "coding-audit",
        "--task-dir",
        str(task),
        "--mutant",
        str(mutant),
        "--alternative",
        str(alternative),
    ]
    assert main([*common, "--out", str(raw)]) == 1
    assert main([*common, "--out", str(repaired), "--extra-checks", str(extra)]) == 0
    before = json.loads((raw / "failed-calibration.json").read_text())
    after = json.loads((repaired / "calibration.json").read_text())
    assert before["control_summary"]["mutant_survival_rate"] == 1
    assert after["control_summary"]["mutant_survival_rate"] == 0
    assert after["control_summary"]["alternative_rejection_rate"] == 0
    assert after["gold"]["f2p_passed"] == 2 and after["gold"]["p2p_passed"] == 1
    assert task_fingerprint(task) == original

    old = amend_checks(task, tmp_path / "checks", tmp_path / "versions")
    (task / "mutant.patch").write_bytes(mutant.read_bytes())
    new = amend_checks(task, tmp_path / "checks", tmp_path / "versions")
    assert old != new and (new / "mutant.patch").is_file() and not (old / "mutant.patch").exists()


def test_red_team_compile_failure_does_not_prove_mutant_detection(tmp_path):
    from stoiceval_live.runtime.verifier import GradeResult
    from stoiceval_live.supervision.gates import redteam_mutant

    task = _create_mini_pr_task(tmp_path)

    class NoChecks(LocalPytestVerifier):
        def grade(self, *args, **kwargs):
            return GradeResult("fail", "FAIL: build_cmd failed", 1, 0, "", "", [])

    def generate(*args):
        return {
            "strategy": "partial_fix",
            "description": "Cannot build",
            "edits": [
                {"path": "src/calc/__init__.py", "before": "return value", "after": "return ("}
            ],
        }

    receipt = redteam_mutant(
        task,
        tmp_path / "redteam.json",
        tmp_path / "redteam.patch",
        tmp_path / "redteam.log",
        llm=CallableLLMProvider(generate),
        verifier=NoChecks(),
        config=EngineConfig(),
    )
    assert receipt["caught_by"] == "none" and receipt["verdict"] == "invalid_control"
    assert receipt["retryable"] and not receipt["weak_verifier"]


def test_changed_parameters_cannot_pass_via_a_smaller_suite(tmp_path):
    task = _create_mini_pr_task(tmp_path)
    tests = task / "tests.patch"
    tests.write_text(
        tests.read_text()
        .replace("+1,10 @@", "+1,11 @@")
        .replace(
            "+def test_upper_bound_and_nan():",
            "+@pytest.mark.parametrize('value', getattr(clamp_rate, 'examples', [25, 30]))\n"
            "+def test_upper_bound_and_nan(value):",
        )
        .replace("clamp_rate(25.0,", "clamp_rate(value,")
    )
    reference = (task / "reference.patch").read_text()
    changed = reference.replace("+1,10 @@", "+1,11 @@") + "+clamp_rate.examples = [25]\n"
    (task / "alternative-smaller.patch").write_text(changed)
    pipe = LiveEvalPipeline(
        config=EngineConfig(enable_redteam=False), llm=CallableLLMProvider(lambda *_: {})
    )
    with pytest.raises(CalibrationFailure, match="control"):
        pipe.calibrate_task(task, tmp_path)
    evidence = json.loads((tmp_path / "failed-calibration.json").read_text())
    control = evidence["controls"]["alternative-smaller"]
    assert control["verdict"] == "pass" and control["reason"] == "test_case_drift"
    assert evidence["control_summary"]["alternative_rejection_rate"] is None

    def solver(work, _attempt):
        subprocess.run(
            ["git", "apply", str(task / "alternative-smaller.patch")], cwd=work, check=True
        )

    result = pipe._run_blind_trial(
        task,
        FunctionSolverAdapter("smaller", solver),
        tmp_path / "trial",
        evidence["gold"]["case_digests"],
    )
    assert result["verdict"] == "infra_error" and result["deadline_delivery"] is None
    assert result["strict_resolve"] == 0 and result["gated_fix_rate"] == 0


def test_pitfall_memory_excludes_same_pr_and_retrieves_similar_module(tmp_path: Path) -> None:
    store = PitfallMemoryStore(tmp_path / "mem")
    store.record_lesson(
        repo="acme/calc",
        source_task_id="calc-1",
        source_pr=1,
        paths=["src/calc/__init__.py"],
        findings=["Missing NaN ValueError exception contract in clamp_rate spec"],
        improvements=["Always state ValueError on NaN inputs"],
    )
    store.record_lesson(
        repo="acme/calc",
        source_task_id="calc-9",
        source_pr=9,
        paths=["src/calc/__init__.py"],
        findings=["Spec omitted ValueError exception contract for clamp_rate NaN"],
        improvements=["Explicitly document ValueError for NaN"],
    )

    # Querying for PR #1 must NEVER return lesson from PR #1, only PR #9
    _, hits = store.retrieve_for_task(
        repo="acme/calc",
        task_id="calc-1",
        pr_number=1,
        query_text="clamp_rate ValueError NaN contract",
        paths=["src/calc/__init__.py"],
    )
    assert len(hits) == 1
    assert hits[0]["topic"] == "missing-error-contract"


def test_authoring_memory_has_no_fixed_hit_count(tmp_path: Path, monkeypatch) -> None:
    store = PitfallMemoryStore(tmp_path / "mem")
    facts = {
        str(i): dict(id=str(i), repo="acme/calc", topic=str(i), title="clamp_rate",
                     statement="clamp_rate", applicability="calc", source_pr=i)
        for i in range(8)
    }
    monkeypatch.setattr(store, "load_snapshot", lambda: {"track": "authoring", "facts": facts})
    query = dict(repo="acme/calc", task_id="calc-0", pr_number=0,
                 query_text="clamp_rate", paths=[], min_score=0)
    _, hits = store.retrieve_for_task(**query)
    assert {hit["id"] for hit in hits} == set(facts) - {"0"}
    assert len(store.retrieve_for_task(**query, limit=2)[1]) == 2
    assert len(store.retrieve_for_task(**query, max_chars=200)[1]) == 1


def test_end_to_end_pipeline_with_all_four_gates_and_exports(tmp_path: Path) -> None:
    task_dir = _create_mini_pr_task(tmp_path)
    review_calls = {"count": 0}

    def llm_handler(prompt: str, instructions: str, schema: dict, model: str) -> dict:
        req = set(schema.get("required") or [])
        # Authoring turn
        if req == {"decision", "instruction", "counterexample", "mutation", "pytest"}:
            return {
                "decision": "draft",
                "instruction": "Update `calc.clamp_rate(value, max_rate=10.0)` to cap values above `max_rate`.",
                "counterexample": "Caps upper bound but forgets to raise ValueError on NaN.",
                "mutation": {
                    "path": "src/calc/__init__.py",
                    "before": "    if math.isnan(value):\n        raise ValueError('value must not be NaN')\n",
                    "after": "",
                },
                "pytest": "",
            }
        # Red-Team turn
        if req == {"strategy", "description", "edits"}:
            return {
                "strategy": "partial_fix",
                "description": "Clamp upper bound only without handling NaN.",
                "edits": [
                    {
                        "path": "src/calc/__init__.py",
                        "before": "    return value",
                        "after": "    return min(value, max_rate)",
                    }
                ],
            }
        # Blind Spec-Probe planner turn
        if req == {"files_to_read", "grep_patterns"}:
            return {"files_to_read": ["src/calc/__init__.py"], "grep_patterns": ["clamp_rate"]}
        # Blind Spec-Probe verdict turn
        if req == {
            "entry_points",
            "expected_behaviors",
            "contract_ambiguities",
            "localization_effort",
            "confidence",
        }:
            payload = json.loads(prompt)
            has_nan_clause = "NaN" in payload["instruction"]
            return {
                "entry_points": ["calc.clamp_rate(value: float, max_rate: float = 10.0) -> float"],
                "expected_behaviors": ["Clamp values > max_rate to max_rate"],
                "contract_ambiguities": (
                    [] if has_nan_clause else ["Behavior on NaN inputs is unspecified"]
                ),
                "localization_effort": ["Inspect clamp_rate implementation in calc package"],
                "confidence": "high" if has_nan_clause else "medium",
            }
        # Reviewer turn: first revise to clarify NaN based on Blind Probe, then accept
        if req == {"decision", "findings", "improvements", "revised_instruction"}:
            review_calls["count"] += 1
            if review_calls["count"] == 1:
                return {
                    "decision": "revise",
                    "findings": ["Blind probe flagged unspecified NaN handling tested in tests.patch."],
                    "improvements": ["Specify ValueError when value is NaN."],
                    "revised_instruction": (
                        "Update `calc.clamp_rate(value: float, max_rate: float = 10.0) -> float` so that:\n"
                        "- Values `< 0` return `0.0`.\n"
                        "- Values `> max_rate` return `max_rate`.\n"
                        "- Passing `NaN` raises `ValueError`."
                    ),
                }
            return {
                "decision": "accept",
                "findings": ["Spec is clear, blind probe shows no ambiguities, red-team mutant failed."],
                "improvements": [],
                "revised_instruction": None,
            }
        # Trial-Disagreement Arbitrator turn
        if req == {"classification", "score_eligible", "evidence", "recommended_action"}:
            payload = json.loads(prompt)
            assert set(payload["trials"].keys()) == {"A", "B"}
            return {
                "classification": "MODEL_FAILURE",
                "score_eligible": True,
                "evidence": ["Failing solver ignored explicit NaN ValueError requirement in spec."],
                "recommended_action": "freeze",
            }
        raise AssertionError(f"Unexpected schema: {req}")

    def good_solver(workspace: Path, _attempt_dir: Path) -> None:
        assert (workspace / "TASK.md").is_file()
        assert not (workspace / "tests.patch").exists()
        assert not (workspace / "reference.patch").exists()
        (workspace / "src" / "calc" / "__init__.py").write_text(
            "import math\n\n"
            "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
            "    if math.isnan(value):\n"
            "        raise ValueError('NaN not allowed')\n"
            "    if value < 0:\n"
            "        return 0.0\n"
            "    return min(value, max_rate)\n",
            encoding="utf-8",
        )

    def partial_solver(workspace: Path, _attempt_dir: Path) -> None:
        (workspace / "src" / "calc" / "__init__.py").write_text(
            "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
            "    if value < 0:\n"
            "        return 0.0\n"
            "    return min(value, max_rate)\n",
            encoding="utf-8",
        )

    out_root = tmp_path / "out"
    config = EngineConfig(language="en")
    verifier = LocalPytestVerifier()
    pipeline = LiveEvalPipeline(
        config=config,
        llm=CallableLLMProvider(llm_handler),
        verifier=verifier,
        solvers=[
            FunctionSolverAdapter("solver-alpha", good_solver),
            FunctionSolverAdapter("solver-beta", partial_solver),
        ],
        memory_store=PitfallMemoryStore(tmp_path / "pitfalls"),
    )

    result = pipeline.process_task(task_dir, out_root)
    assert result["status"] == "evaluated"
    assert result["score_eligible"] is True
    assert result["models"]["solver-alpha"]["verdict"] == "pass"
    assert result["models"]["solver-beta"]["verdict"] == "fail"
    assert result["arbitration"]["classification"] == "MODEL_FAILURE"
    assert review_calls["count"] == 2

    # Verify strict checksum-validated blind export and Harbor export
    index_path = out_root / "index.json"
    atomic_write_json(index_path, {"models": ["solver-alpha", "solver-beta"], "tasks": [result]})
    blind_dest = tmp_path / "blind_export"
    export_blind_release(index_path, "calc-1", blind_dest, verifier_salt=verifier.identity)
    assert (blind_dest / "TASK.md").is_file()
    assert not (blind_dest / "tests.patch").exists()

    harbor_dest = tmp_path / "harbor_export"
    export_harbor_task(Path(result["release"]), harbor_dest)
    assert (harbor_dest / "tests" / "test.sh").is_file()
    assert (harbor_dest / "environment" / "base.tar.gz").is_file()
