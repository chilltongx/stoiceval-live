"""End-to-end offline tests for PitfallMemoryStore and LiveEvalPipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.adapters.solver import FunctionSolverAdapter
from stoiceval_live.config import EngineConfig
from stoiceval_live.engine.pipeline import LiveEvalPipeline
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
