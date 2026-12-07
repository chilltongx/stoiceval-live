"""Zero-API-key offline end-to-end demo of StoicEval Live's 4-gate adversarial pipeline.

Run:
    python examples/demo_offline_pipeline.py
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.adapters.solver import FunctionSolverAdapter
from stoiceval_live.config import EngineConfig
from stoiceval_live.engine.pipeline import LiveEvalPipeline
from stoiceval_live.engine.report import render_markdown_report
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.packager import build_task_package
from stoiceval_live.runtime.verifier import LocalPytestVerifier
from stoiceval_live.utils import atomic_write_json


def _make_demo_pr_package(root: Path) -> Path:
    repo = root / "demo_repo"
    (repo / "src" / "ratelimit").mkdir(parents=True)
    (repo / "tests").mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    (repo / "src" / "ratelimit" / "__init__.py").write_text(
        "def compute_delay(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:\n"
        "    return base * (2 ** attempt)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_delay.py").write_text(
        "from ratelimit import compute_delay\n\n"
        "def test_initial_delay():\n"
        "    assert compute_delay(0) == 0.5\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("-c", "user.name=Demo", "-c", "user.email=demo@local", "commit", "-qm", "base")
    base_sha = git("rev-parse", "HEAD")

    (repo / "src" / "ratelimit" / "__init__.py").write_text(
        "def compute_delay(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:\n"
        "    if attempt < 0:\n"
        "        raise ValueError('attempt must be non-negative')\n"
        "    return min(base * (2 ** attempt), cap)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_delay.py").write_text(
        "import pytest\n"
        "from ratelimit import compute_delay\n\n"
        "def test_initial_delay():\n"
        "    assert compute_delay(0) == 0.5\n\n"
        "def test_delay_capped_and_validates_attempt():\n"
        "    assert compute_delay(10, base=0.5, cap=10.0) == 10.0\n"
        "    with pytest.raises(ValueError):\n"
        "        compute_delay(-1)\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("-c", "user.name=Demo", "-c", "user.email=demo@local", "commit", "-qm", "fix cap & negative")
    merge_sha = git("rev-parse", "HEAD")

    task = root / "packages" / "ratelimit-1"
    task.mkdir(parents=True)
    atomic_write_json(
        task / "source.json",
        {
            "repo": "example/ratelimit",
            "number": 1,
            "pr": "https://github.com/example/ratelimit/pull/1",
            "base_commit": base_sha,
            "merge_commit": merge_sha,
            "source_glob": "src/ratelimit/**",
            "source_paths": ["src/ratelimit/__init__.py"],
            "test_paths": ["tests/test_delay.py"],
            "python_roots": ["src"],
            "f2p_checks": [
                "tests/test_delay.py::test_delay_capped_and_validates_attempt",
            ],
            "p2p_checks": [
                "tests/test_delay.py::test_initial_delay",
            ],
            "checks": [
                "tests/test_delay.py::test_delay_capped_and_validates_attempt",
                "tests/test_delay.py::test_initial_delay",
            ],
            "task_mode": "feature_contract",
            "timeout_sec": 60,
        },
    )
    (task / "instruction.md").write_text("Cap backoff delay at cap.\n", encoding="utf-8")
    build_task_package(task, repo)
    return task


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="stoiceval-demo-") as td:
        root = Path(td)
        task = _make_demo_pr_package(root)
        review_round = {"n": 0}

        def demo_llm(prompt: str, _instructions: str, schema: dict, _model: str) -> dict:
            req = set(schema.get("required") or [])
            if req == {"decision", "instruction", "counterexample", "mutation", "pytest"}:
                return {
                    "decision": "draft",
                    "instruction": "Update `ratelimit.compute_delay(attempt, base=0.5, cap=10.0)` to cap delays at `cap`.",
                    "counterexample": "Caps delay at `cap` but fails to reject negative `attempt` values.",
                    "mutation": {
                        "path": "src/ratelimit/__init__.py",
                        "before": "    if attempt < 0:\n        raise ValueError('attempt must be non-negative')\n",
                        "after": "",
                    },
                    "pytest": "",
                }
            if req == {"strategy", "description", "edits"}:
                return {
                    "strategy": "partial_fix",
                    "description": "Only apply min(..., cap) without validating attempt < 0.",
                    "edits": [
                        {
                            "path": "src/ratelimit/__init__.py",
                            "before": "    return base * (2 ** attempt)",
                            "after": "    return min(base * (2 ** attempt), cap)",
                        }
                    ],
                }
            if req == {"files_to_read", "grep_patterns"}:
                return {"files_to_read": ["src/ratelimit/__init__.py"], "grep_patterns": ["compute_delay"]}
            if req == {
                "entry_points",
                "expected_behaviors",
                "contract_ambiguities",
                "localization_effort",
                "confidence",
            }:
                payload = json.loads(prompt)
                clear = "negative" in payload["instruction"].lower()
                return {
                    "entry_points": ["ratelimit.compute_delay(attempt: int, base: float = 0.5, cap: float = 10.0)"],
                    "expected_behaviors": ["Return min(base * (2 ** attempt), cap)"],
                    "contract_ambiguities": (
                        [] if clear else ["Behavior for negative `attempt` is unspecified"]
                    ),
                    "localization_effort": [],
                    "confidence": "high" if clear else "medium",
                }
            if req == {"decision", "findings", "improvements", "revised_instruction"}:
                review_round["n"] += 1
                if review_round["n"] == 1:
                    return {
                        "decision": "revise",
                        "findings": ["Blind Spec-Probe detected missing negative-attempt error contract."],
                        "improvements": ["Explicitly document that negative `attempt` raises `ValueError`."],
                        "revised_instruction": (
                            "Update `ratelimit.compute_delay(attempt: int, base: float = 0.5, cap: float = 10.0) -> float`:\n"
                            "- Return `min(base * (2 ** attempt), cap)`.\n"
                            "- Raise `ValueError` if `attempt < 0`."
                        ),
                    }
                return {
                    "decision": "accept",
                    "findings": ["Blind probe clear, red-team exploit failed, calibration green."],
                    "improvements": [],
                    "revised_instruction": None,
                }
            if req == {"classification", "score_eligible", "evidence", "recommended_action"}:
                return {
                    "classification": "MODEL_FAILURE",
                    "score_eligible": True,
                    "evidence": ["Failing solver omitted the explicitly specified `ValueError` on `attempt < 0`."],
                    "recommended_action": "freeze",
                }
            raise RuntimeError(f"Unhandled schema: {req}")

        def solver_complete(workspace: Path, _attempt: Path) -> None:
            (workspace / "src" / "ratelimit" / "__init__.py").write_text(
                "def compute_delay(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:\n"
                "    if attempt < 0:\n"
                "        raise ValueError('negative attempt')\n"
                "    return min(base * (2 ** attempt), cap)\n",
                encoding="utf-8",
            )

        def solver_incomplete(workspace: Path, _attempt: Path) -> None:
            (workspace / "src" / "ratelimit" / "__init__.py").write_text(
                "def compute_delay(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:\n"
                "    return min(base * (2 ** attempt), cap)\n",
                encoding="utf-8",
            )

        out = root / "out"
        pipeline = LiveEvalPipeline(
            config=EngineConfig(language="en"),
            llm=CallableLLMProvider(demo_llm),
            verifier=LocalPytestVerifier(),
            solvers=[
                FunctionSolverAdapter("agent-complete", solver_complete),
                FunctionSolverAdapter("agent-incomplete", solver_incomplete),
            ],
            memory_store=PitfallMemoryStore(root / "pitfalls"),
        )
        res = pipeline.process_task(task, out)
        report = {
            "models": ["agent-complete", "agent-incomplete"],
            "tasks": [res],
        }
        print(render_markdown_report(report, out))
        print("Arbitration:", json.dumps(res["arbitration"], indent=2))


if __name__ == "__main__":
    main()
