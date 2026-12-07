"""End-to-end tests for Backward Feature Stripping (`stripper.py`) and 4-layer Stratified Scorer."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.adapters.solver import FunctionSolverAdapter
from stoiceval_live.config import EngineConfig, RepoProfile
from stoiceval_live.engine.pipeline import LiveEvalPipeline
from stoiceval_live.engine.report import render_markdown_report
from stoiceval_live.package.packager import unpack_blind_workspace
from stoiceval_live.runtime.scorer import (
    ScoringConfig,
    classify_f2p_check_tiers,
    compute_stratified_score,
)
from stoiceval_live.runtime.verifier import GradeResult, LocalPytestVerifier
from stoiceval_live.strip.stripper import (
    StripConfig,
    StripValidationError,
    build_stripped_task_package,
    nominate_strip_targets_from_queue,
)
from stoiceval_live.utils import UTC, format_iso
from stoiceval_live.watch.queue import connect_queue, scan_repository


def _create_multi_file_feature_repo(tmp_path: Path) -> tuple[Path, RepoProfile]:
    """Create a real multi-file git repo with shared P2P core + F2P-only subsystem."""
    repo = tmp_path / "taskflow_repo"
    (repo / "src" / "taskflow").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "taskflow" / "__init__.py").write_text(
        "from .core import PipelineScheduler, normalize_key\n"
        "from .retry import compute_retry_schedule\n\n"
        "__all__ = ['PipelineScheduler', 'normalize_key', 'compute_retry_schedule']\n",
        encoding="utf-8",
    )
    (repo / "src" / "taskflow" / "core.py").write_text(
        "from __future__ import annotations\n"
        "import threading\n\n"
        "__all__ = ['normalize_key', 'PipelineScheduler']\n\n"
        "def normalize_key(raw: str) -> str:\n"
        "    return raw.strip().lower().replace(' ', '_')\n\n"
        "def _topological_sort_internal(deps: dict[str, list[str]]) -> list[str]:\n"
        "    \"\"\"Secret internal Kahn sort implementation that should be deleted.\"\"\"\n"
        "    indegree = {k: 0 for k in deps}\n"
        "    for node, parents in deps.items():\n"
        "        for p in parents:\n"
        "            indegree.setdefault(p, 0)\n"
        "            indegree[node] = indegree.get(node, 0) + 1\n"
        "    ready = sorted(k for k, d in indegree.items() if d == 0)\n"
        "    order: list[str] = []\n"
        "    while ready:\n"
        "        cur = ready.pop(0)\n"
        "        order.append(cur)\n"
        "        for nxt, parents in deps.items():\n"
        "            if cur in parents:\n"
        "                indegree[nxt] -= 1\n"
        "                if indegree[nxt] == 0:\n"
        "                    ready.append(nxt)\n"
        "                    ready.sort()\n"
        "    if len(order) != len(indegree):\n"
        "        raise ValueError('cycle detected in dependency graph')\n"
        "    return order\n\n"
        "class PipelineScheduler:\n"
        "    def __init__(self) -> None:\n"
        "        self._lock = threading.Lock()\n"
        "        self._completed: list[str] = []\n\n"
        "    def run(self, deps: dict[str, list[str]]) -> list[str]:\n"
        "        \"\"\"Step-by-step algorithm docstring that must be wiped on strip.\"\"\"\n"
        "        normalized = {normalize_key(k): [normalize_key(p) for p in v] for k, v in deps.items()}\n"
        "        order = _topological_sort_internal(normalized)\n"
        "        with self._lock:\n"
        "            self._completed = list(order)\n"
        "        return order\n",
        encoding="utf-8",
    )
    (repo / "src" / "taskflow" / "retry.py").write_text(
        "__all__ = ['compute_retry_schedule']\n\n"
        "def _jitter_slot(attempt: int, base: float) -> float:\n"
        "    slot = base * (2 ** attempt)\n"
        "    return round(slot, 4)\n\n"
        "def compute_retry_schedule(max_attempts: int, base: float = 0.5, cap: float = 10.0) -> list[float]:\n"
        "    \"\"\"Compute capped exponential schedule; docstring should be stripped.\"\"\"\n"
        "    if max_attempts < 0:\n"
        "        raise ValueError('max_attempts must be >= 0')\n"
        "    return [min(_jitter_slot(i, base), cap) for i in range(max_attempts)]\n",
        encoding="utf-8",
    )
    # P2P regression tests (shared utility)
    (repo / "tests" / "test_core_p2p.py").write_text(
        "from taskflow import normalize_key\n\n"
        "def test_normalize_key_trims_and_lowercases():\n"
        "    assert normalize_key('  Build Step  ') == 'build_step'\n",
        encoding="utf-8",
    )
    # F2P feature tests covering all 4 tiers + 1 white-box coupled test
    (repo / "tests" / "test_scheduler_f2p.py").write_text(
        "import concurrent.futures\n"
        "import pytest\n"
        "from taskflow import PipelineScheduler, compute_retry_schedule\n"
        "from taskflow.core import _topological_sort_internal\n\n"
        "def test_schedule_basic_dag():\n"
        "    sched = PipelineScheduler()\n"
        "    assert sched.run({'deploy': ['build'], 'build': []}) == ['build', 'deploy']\n\n"
        "def test_schedule_cycle_raises_error():\n"
        "    sched = PipelineScheduler()\n"
        "    with pytest.raises(ValueError):\n"
        "        sched.run({'a': ['b'], 'b': ['a']})\n\n"
        "def test_pipeline_integration_workflow():\n"
        "    sched = PipelineScheduler()\n"
        "    order = sched.run({' Ship ': [' Test '], 'Test': ['Build'], 'Build': []})\n"
        "    assert order == ['build', 'test', 'ship']\n"
        "    assert compute_retry_schedule(3, base=0.5, cap=1.5) == [0.5, 1.0, 1.5]\n\n"
        "def test_retry_negative_invalid():\n"
        "    with pytest.raises(ValueError):\n"
        "        compute_retry_schedule(-1)\n\n"
        "def test_scheduler_concurrent_race_stress():\n"
        "    sched = PipelineScheduler()\n"
        "    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:\n"
        "        futs = [pool.submit(sched.run, {'b': ['a'], 'a': []}) for _ in range(16)]\n"
        "        assert all(f.result() == ['a', 'b'] for f in futs)\n\n"
        "def test_whitebox_internal_sort():\n"
        "    assert _topological_sort_internal({'b': ['a'], 'a': []}) == ['a', 'b']\n",
        encoding="utf-8",
    )

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True)

    git("init", "-q")
    git("add", "-A")
    git("-c", "user.name=Dev", "-c", "user.email=dev@local", "commit", "-qm", "head")

    profile = RepoProfile(
        repo="acme/taskflow",
        source_prefix="src/taskflow/",
        allowed_prefixes=("src/taskflow/",),
        source_globs=("src/taskflow/**",),
        test_prefix="tests/",
        python_roots=("src", "."),
    )
    return repo, profile


def test_backward_feature_stripping_traces_strips_detects_whitebox_and_calibrates(tmp_path: Path) -> None:
    repo, profile = _create_multi_file_feature_repo(tmp_path)

    # 1. Run with whitebox_policy="flag" to inspect white-box coupling detection
    flagged_dir = tmp_path / "out" / "taskflow-flagged"
    build_stripped_task_package(
        repo,
        flagged_dir,
        task_id="taskflow-flagged",
        profile=profile,
        f2p_selectors=["tests/test_scheduler_f2p.py"],
        strip_config=StripConfig(min_files=2, min_units=3, min_stripped_lines=10, whitebox_policy="flag"),
    )
    meta = json.loads((flagged_dir / "source.json").read_text(encoding="utf-8"))
    assert meta["origin"] == "backward_feature_strip"
    assert meta["stripped_summary"]["files_count"] == 2
    assert meta["stripped_summary"]["deleted_internal_units"] >= 2  # _topological_sort_internal + _jitter_slot
    assert meta["stripped_summary"]["residual_clue_warnings"] == []

    # White-box detector must flag ONLY test_whitebox_internal_sort
    wb = meta["whitebox_couplings"]
    assert wb["coupled_checks"] == ["tests/test_scheduler_f2p.py::test_whitebox_internal_sort"]
    assert len(wb["clean_checks"]) == 5

    # Verify tiered F2P weights cover all 4 capability tiers
    tiers = {v["tier"] for v in meta["f2p_weights"].values()}
    assert {"core_contract", "edge_error", "integration_e2e", "non_functional"}.issubset(tiers)

    # Verify blind workspace hides F2P tests, preserves P2P tests & normalize_key, wipes docstrings & deletes internals
    blind_dir = tmp_path / "blind_check"
    unpack_blind_workspace(flagged_dir, blind_dir)
    assert not (blind_dir / "tests" / "test_scheduler_f2p.py").exists()
    assert (blind_dir / "tests" / "test_core_p2p.py").is_file()
    stripped_core = (blind_dir / "src" / "taskflow" / "core.py").read_text(encoding="utf-8")
    assert "def normalize_key" in stripped_core
    assert "_topological_sort_internal" not in stripped_core
    assert "Secret internal Kahn sort" not in stripped_core
    assert "Step-by-step algorithm docstring" not in stripped_core
    assert "NotImplementedError" in stripped_core

    # 2. Run with whitebox_policy="exclude" and verify full dual-track baseline/gold calibration!
    clean_dir = tmp_path / "out" / "taskflow-clean"
    build_stripped_task_package(
        repo,
        clean_dir,
        task_id="taskflow-clean",
        profile=profile,
        f2p_selectors=["tests/test_scheduler_f2p.py"],
        strip_config=StripConfig(min_files=2, min_units=3, min_stripped_lines=10, whitebox_policy="exclude"),
    )
    verifier = LocalPytestVerifier()
    base_f2p = verifier.grade(clean_dir, None, tmp_path / "base_f2p.log", scope="f2p")
    base_p2p = verifier.grade(clean_dir, None, tmp_path / "base_p2p.log", scope="p2p")
    gold_all = verifier.grade(clean_dir, clean_dir / "reference.patch", tmp_path / "gold.log", scope="all")

    assert base_f2p.verdict == "fail"
    assert base_p2p.verdict == "pass"
    assert gold_all.verdict == "pass"

    clean_meta = json.loads((clean_dir / "source.json").read_text(encoding="utf-8"))
    gold_score = compute_stratified_score(gold_all, clean_meta)
    assert gold_score.strict_resolve == 1
    assert gold_score.gated_fix_rate == 1.0
    assert gold_score.p2p_gate_passed is True
    assert gold_score.needs_arbitration is False


def test_mixed_test_file_hides_only_f2p_functions_in_base(tmp_path: Path) -> None:
    repo = tmp_path / "mixed_repo"
    (repo / "src" / "mini").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "mini" / "__init__.py").write_text(
        "def stable(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def target_feature(x: int) -> int:\n"
        "    a = x * 2\n"
        "    b = a + 5\n"
        "    return b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_all.py").write_text(
        "from mini import stable, target_feature\n\n"
        "def test_stable_p2p():\n"
        "    assert stable(1) == 2\n\n"
        "def test_feature_f2p():\n"
        "    assert target_feature(3) == 11\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=D", "-c", "user.email=d@l", "commit", "-qm", "init"],
        check=True,
    )
    profile = RepoProfile(
        repo="acme/mini",
        source_prefix="src/mini/",
        allowed_prefixes=("src/mini/",),
        test_prefix="tests/",
        python_roots=("src", "."),
    )
    pkg = tmp_path / "pkg" / "mini-strip"
    build_stripped_task_package(
        repo,
        pkg,
        task_id="mini-strip",
        profile=profile,
        f2p_selectors=["tests/test_all.py::test_feature_f2p"],
        strip_config=StripConfig(min_stripped_lines=2),
    )
    blind = tmp_path / "blind_mixed"
    unpack_blind_workspace(pkg, blind)
    base_test_text = (blind / "tests" / "test_all.py").read_text(encoding="utf-8")
    assert "def test_stable_p2p" in base_test_text
    assert "def test_feature_f2p" not in base_test_text

    verifier = LocalPytestVerifier()
    assert verifier.grade(pkg, None, tmp_path / "m_bf2p.log", scope="f2p").verdict == "fail"
    assert verifier.grade(pkg, None, tmp_path / "m_bp2p.log", scope="p2p").verdict == "pass"
    assert verifier.grade(pkg, pkg / "reference.patch", tmp_path / "m_gold.log", scope="all").verdict == "pass"


def test_four_layer_stratified_scorer_gates_weights_and_arbitration_trigger() -> None:
    f2p = [
        "tests/t.py::test_core_parse",
        "tests/t.py::test_invalid_input_error",
        "tests/t.py::test_e2e_workflow_integration",
        "tests/t.py::test_concurrent_race_stress",
    ]
    p2p = ["tests/p.py::test_reg_1", "tests/p.py::test_reg_2"]
    weights = classify_f2p_check_tiers(f2p)
    assert weights[f2p[0]]["tier"] == "core_contract"
    assert weights[f2p[1]]["tier"] == "edge_error"
    assert weights[f2p[2]]["tier"] == "integration_e2e"
    assert weights[f2p[3]]["tier"] == "non_functional"
    meta = {"f2p_checks": f2p, "p2p_checks": p2p, "checks": f2p + p2p, "f2p_weights": weights}

    # Case 1: Layer 0 integrity failure -> everything 0
    bad_patch = GradeResult("fail", "INVALID_PATCH", 1, 0.1, "x.log", "abc", ["INVALID_PATCH"])
    s0 = compute_stratified_score(bad_patch, meta)
    assert s0.integrity_passed is False
    assert s0.strict_resolve == 0
    assert s0.gated_fix_rate == 0.0
    assert s0.gate_failed and s0.gate_failed.startswith("layer0_integrity")

    # Case 2: Layer 1 P2P regression failure -> all F2P pass, 1/2 P2P fails -> gated_fix_rate == 0.0
    p2p_broken = GradeResult(
        "fail",
        "FAIL",
        1,
        1.0,
        "x.log",
        "abc",
        ["FAILED tests/p.py::test_reg_2"],
        check_outcomes={
            f2p[0]: "pass",
            f2p[1]: "pass",
            f2p[2]: "pass",
            f2p[3]: "pass",
            p2p[0]: "pass",
            p2p[1]: "fail",
        },
    )
    s1 = compute_stratified_score(p2p_broken, meta)
    assert s1.integrity_passed is True
    assert s1.p2p_gate_passed is False
    assert s1.strict_resolve == 0
    assert s1.raw_fix_rate == 1.0
    assert s1.gated_fix_rate == 0.0
    assert s1.soft_score == 0.0  # 0.50 < p2p_soft_min_rate (0.98)
    assert s1.needs_arbitration is False

    # Case 3: Layer 2 + Layer 3 high-FixRate failure (core+e2e+non_func pass = 5.0/6.5 = 0.7692, 100% P2P)
    high_partial = GradeResult(
        "fail",
        "FAIL",
        1,
        1.0,
        "x.log",
        "abc",
        ["FAILED tests/t.py::test_invalid_input_error"],
        check_outcomes={
            f2p[0]: "pass",
            f2p[1]: "fail",
            f2p[2]: "pass",
            f2p[3]: "pass",
            p2p[0]: "pass",
            p2p[1]: "pass",
        },
    )
    s3 = compute_stratified_score(high_partial, meta, config=ScoringConfig())
    assert s3.p2p_gate_passed is True
    assert s3.strict_resolve == 0
    assert s3.gated_fix_rate == round(5.0 / 6.5, 4)
    assert s3.needs_arbitration is True
    assert s3.arbitration_reason is not None


def test_stripped_task_runs_through_pipeline_with_stratified_report_and_arbitration(tmp_path: Path) -> None:
    repo, profile = _create_multi_file_feature_repo(tmp_path)
    pkg = tmp_path / "pkg" / "taskflow-strip"
    build_stripped_task_package(
        repo,
        pkg,
        task_id="taskflow-strip",
        profile=profile,
        f2p_selectors=["tests/test_scheduler_f2p.py"],
        strip_config=StripConfig(min_files=2, min_units=3, min_stripped_lines=10, whitebox_policy="exclude"),
    )

    arb_seen = {"called": False, "gated_fix_rate": None}

    def llm_handler(prompt: str, _inst: str, schema: dict, _model: str) -> dict:
        req = set(schema.get("required") or [])
        if req == {"decision", "findings", "improvements", "revised_instruction"}:
            return {
                "decision": "accept",
                "findings": ["Stripped task clean and calibrated."],
                "improvements": [],
                "revised_instruction": None,
            }
        if req == {"classification", "score_eligible", "evidence", "recommended_action"}:
            payload = json.loads(prompt)
            arb_seen["called"] = True
            arb_seen["gated_fix_rate"] = payload["trials"]["A"]["gated_fix_rate"]
            return {
                "classification": "MODEL_FAILURE",
                "score_eligible": True,
                "evidence": ["Solver missed negative max_attempts ValueError contract."],
                "recommended_action": "freeze",
            }
        raise AssertionError(f"Unexpected schema: {req}")

    # Partial solver implements PipelineScheduler + retry schedule correctly EXCEPT missing max_attempts < 0 check
    # That passes 4/5 F2P (weighted ~0.81) + 100% P2P -> triggers Layer 3 arbitration even as a single solver!
    def strong_partial_solver(workspace: Path, _attempt: Path) -> None:
        (workspace / "src" / "taskflow" / "core.py").write_text(
            "from __future__ import annotations\n"
            "import threading\n\n"
            "def normalize_key(raw: str) -> str:\n"
            "    return raw.strip().lower().replace(' ', '_')\n\n"
            "class PipelineScheduler:\n"
            "    def __init__(self) -> None:\n"
            "        self._lock = threading.Lock()\n"
            "    def run(self, deps: dict[str, list[str]]) -> list[str]:\n"
            "        norm = {normalize_key(k): [normalize_key(p) for p in v] for k, v in deps.items()}\n"
            "        indeg = {k: 0 for k in norm}\n"
            "        for n, ps in norm.items():\n"
            "            for p in ps:\n"
            "                indeg.setdefault(p, 0)\n"
            "                indeg[n] = indeg.get(n, 0) + 1\n"
            "        ready = sorted(k for k, d in indeg.items() if d == 0)\n"
            "        out = []\n"
            "        while ready:\n"
            "            cur = ready.pop(0)\n"
            "            out.append(cur)\n"
            "            for n, ps in norm.items():\n"
            "                if cur in ps:\n"
            "                    indeg[n] -= 1\n"
            "                    if indeg[n] == 0:\n"
            "                        ready.append(n)\n"
            "                        ready.sort()\n"
            "        if len(out) != len(indeg):\n"
            "            raise ValueError('cycle')\n"
            "        with self._lock:\n"
            "            return out\n",
            encoding="utf-8",
        )
        (workspace / "src" / "taskflow" / "retry.py").write_text(
            "def compute_retry_schedule(max_attempts: int, base: float = 0.5, cap: float = 10.0) -> list[float]:\n"
            "    return [min(round(base * (2 ** i), 4), cap) for i in range(max(0, max_attempts))]\n",
            encoding="utf-8",
        )

    out_root = tmp_path / "eval_out"
    config = EngineConfig(
        language="en",
        enable_authoring=False,
        enable_blind_probe=False,
        enable_redteam=False,
        enable_arbitrator=True,
    )
    pipeline = LiveEvalPipeline(
        config=config,
        llm=CallableLLMProvider(llm_handler),
        verifier=LocalPytestVerifier(),
        solvers=[FunctionSolverAdapter("agent-strong-partial", strong_partial_solver)],
    )
    res = pipeline.process_task(pkg, out_root)
    assert res["status"] == "evaluated"
    trial = res["models"]["agent-strong-partial"]
    assert trial["strict_resolve"] == 0
    assert trial["gated_fix_rate"] > 0.70
    assert trial["needs_arbitration"] is True
    assert arb_seen["called"] is True
    assert arb_seen["gated_fix_rate"] == trial["gated_fix_rate"]

    md = render_markdown_report({"models": ["agent-strong-partial"], "tasks": [res]}, out_root)
    assert "Strict Resolve@1" in md
    assert "Avg Gated Fix Rate" in md
    assert "fail (fix=" in md


def test_sys_monitoring_docs_stripping_and_hard_residual_gate(tmp_path: Path) -> None:
    repo, profile = _create_multi_file_feature_repo(tmp_path)
    (repo / "CHANGELOG.md").write_text("# Changelog\n- Added PipelineScheduler DAG engine\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "scheduler.md").write_text(
        "# PipelineScheduler\nUses Kahn topological ordering with thread locks.\n",
        encoding="utf-8",
    )
    (repo / "docs" / "install.md").write_text("# Install\npip install taskflow\n", encoding="utf-8")
    (repo / "README.md").write_text("# Taskflow\nLightweight task utilities.\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=D", "-c", "user.email=d@l", "commit", "-qm", "docs"],
        check=True,
    )

    pkg = tmp_path / "pkg" / "taskflow-docs"
    build_stripped_task_package(
        repo,
        pkg,
        task_id="taskflow-docs",
        profile=profile,
        f2p_selectors=["tests/test_scheduler_f2p.py"],
        strip_config=StripConfig(min_files=2, min_units=3, min_stripped_lines=10, whitebox_policy="exclude"),
    )
    meta = json.loads((pkg / "source.json").read_text(encoding="utf-8"))
    summary = meta["stripped_summary"]
    if sys.version_info >= (3, 12):
        assert summary["tracer_backend"] == "sys.monitoring"
    assert "CHANGELOG.md" in summary["stripped_doc_files"]
    assert "docs/scheduler.md" in summary["stripped_doc_files"]
    assert "docs/install.md" not in summary["stripped_doc_files"]

    blind = tmp_path / "blind_docs"
    unpack_blind_workspace(pkg, blind)
    assert not (blind / "CHANGELOG.md").exists()
    assert not (blind / "docs" / "scheduler.md").exists()
    assert (blind / "docs" / "install.md").is_file()

    # Now leak a deleted internal helper name into surviving root README.md -> hard residual gate MUST fail!
    (repo / "README.md").write_text(
        "# Taskflow\nInternally powered by `_topological_sort_internal`.\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=D", "-c", "user.email=d@l", "commit", "-qm", "leak readme"],
        check=True,
    )
    with pytest.raises(StripValidationError, match="Residual clue hard gate failed"):
        build_stripped_task_package(
            repo,
            tmp_path / "pkg" / "taskflow-leak",
            task_id="taskflow-leak",
            profile=profile,
            f2p_selectors=["tests/test_scheduler_f2p.py"],
            strip_config=StripConfig(
                min_files=2,
                min_units=3,
                min_stripped_lines=10,
                whitebox_policy="exclude",
                strict_residual_gate=True,
            ),
        )


def test_recency_window_and_watch_queue_to_stripper_bridge(tmp_path: Path) -> None:
    repo = tmp_path / "recency_repo"
    (repo / "src" / "rec").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)

    now = datetime.now(UTC).replace(microsecond=0)
    old_date = format_iso(now - timedelta(days=200))
    recent_date = format_iso(now - timedelta(days=10))

    # Commit 1 (200 days ago): legacy feature + P2P core
    (repo / "src" / "rec" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "rec" / "legacy.py").write_text(
        "def legacy_transform(x: int) -> int:\n"
        "    step1 = x + 10\n"
        "    step2 = step1 * 3\n"
        "    return step2 - 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_legacy.py").write_text(
        "from rec.legacy import legacy_transform\n\n"
        "def test_legacy_value():\n"
        "    assert legacy_transform(2) == 35\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    old_env = {**os.environ, "GIT_AUTHOR_DATE": old_date, "GIT_COMMITTER_DATE": old_date}
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=D", "-c", "user.email=d@l", "commit", "-qm", "old"],
        env=old_env,
        check=True,
    )

    # Commit 2 (10 days ago): brand-new feature
    (repo / "src" / "rec" / "fresh.py").write_text(
        "def _scale_helper(v: int) -> int:\n"
        "    return v * 4\n\n"
        "def fresh_pipeline(nums: list[int]) -> list[int]:\n"
        "    out = []\n"
        "    for n in nums:\n"
        "        if n > 0:\n"
        "            out.append(_scale_helper(n))\n"
        "    return out\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_fresh.py").write_text(
        "from rec.fresh import fresh_pipeline\n\n"
        "def test_fresh_positive():\n"
        "    assert fresh_pipeline([-1, 2, 3]) == [8, 12]\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    recent_env = {**os.environ, "GIT_AUTHOR_DATE": recent_date, "GIT_COMMITTER_DATE": recent_date}
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=D", "-c", "user.email=d@l", "commit", "-qm", "recent"],
        env=recent_env,
        check=True,
    )

    profile = RepoProfile(
        repo="acme/rec",
        source_prefix="src/rec/",
        allowed_prefixes=("src/rec/",),
        test_prefix="tests/",
        python_roots=("src", "."),
    )

    # Old legacy feature must be rejected when recent_days=90
    with pytest.raises(StripValidationError, match="recent_days=90"):
        build_stripped_task_package(
            repo,
            tmp_path / "pkg" / "rec-old",
            task_id="rec-old",
            profile=profile,
            f2p_selectors=["tests/test_legacy.py"],
            strip_config=StripConfig(min_stripped_lines=2, recent_days=90),
        )

    # Recent feature passes recency gate cleanly
    pkg_fresh = tmp_path / "pkg" / "rec-fresh"
    build_stripped_task_package(
        repo,
        pkg_fresh,
        task_id="rec-fresh",
        profile=profile,
        f2p_selectors=["tests/test_fresh.py"],
        strip_config=StripConfig(min_stripped_lines=3, recent_days=90),
    )
    fresh_meta = json.loads((pkg_fresh / "source.json").read_text(encoding="utf-8"))
    assert fresh_meta["source_paths"] == ["src/rec/fresh.py"]
    assert fresh_meta["stripped_summary"]["recent_days"] == 90
    assert fresh_meta["stripped_summary"]["recent_unit_ratio"] == 1.0

    # Test watch SQLite queue -> stripper nomination bridge
    db = connect_queue(tmp_path / "state")
    try:
        old_pr = {
            "number": 10,
            "title": "Add legacy transform router",
            "mergedAt": old_date,
            "repository": {"nameWithOwner": "acme/rec"},
            "labels": {"nodes": [{"name": "enhancement"}]},
            "closingIssuesReferences": {"pageInfo": {"hasNextPage": False}, "nodes": []},
        }
        new_pr = {
            "number": 42,
            "title": "Add fresh streaming workflow pipeline",
            "mergedAt": recent_date,
            "repository": {"nameWithOwner": "acme/rec"},
            "labels": {"nodes": [{"name": "enhancement"}]},
            "closingIssuesReferences": {"pageInfo": {"hasNextPage": False}, "nodes": []},
        }
        scan_repository(
            db,
            "acme/rec",
            now,
            fetch=lambda _r, _s, _e: [old_pr, new_pr],
            bootstrap_days=250,
        )

        def fake_api(endpoint: str) -> list[dict]:
            assert endpoint.startswith("repos/acme/rec/pulls/42/files")
            return [
                {"filename": "src/rec/fresh.py", "status": "added", "changes": 45},
                {"filename": "tests/test_fresh.py", "status": "added", "changes": 25},
            ]

        targets = nominate_strip_targets_from_queue(
            db,
            repo="acme/rec",
            profile=profile,
            config=EngineConfig(min_code_changes=20),
            days=90,
            now=now,
            api_fn=fake_api,
        )
        assert len(targets) == 1
        assert targets[0]["f2p_selectors"] == ["tests/test_fresh.py"]
        assert [p["number"] for p in targets[0]["merged_prs"]] == [42]
    finally:
        db.close()


def test_strip_globs_scope_lock_and_test_local_private_helper_filter(tmp_path: Path) -> None:
    repo, profile = _create_multi_file_feature_repo(tmp_path)
    # Add a test class with BOTH a test-local `self._run_helper` (NOT white-box!)
    # and a real source private attribute access `sched._completed` (IS white-box!)
    (repo / "tests" / "test_scoped.py").write_text(
        "import unittest\n"
        "from taskflow import PipelineScheduler, compute_retry_schedule\n\n"
        "class TestScoped(unittest.TestCase):\n"
        "    def _run_helper(self, deps):\n"
        "        return PipelineScheduler().run(deps)\n\n"
        "    def test_clean_using_test_helper(self):\n"
        "        self.assertEqual(self._run_helper({'b': ['a'], 'a': []}), ['a', 'b'])\n"
        "        self.assertEqual(compute_retry_schedule(2, base=0.5, cap=5.0), [0.5, 1.0])\n\n"
        "    def test_whitebox_source_attr(self):\n"
        "        sched = PipelineScheduler()\n"
        "        sched.run({'b': ['a'], 'a': []})\n"
        "        self.assertEqual(sched._completed, ['a', 'b'])\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=D", "-c", "user.email=d@l", "commit", "-qm", "scoped test"],
        check=True,
    )

    pkg = tmp_path / "pkg" / "taskflow-globs"
    build_stripped_task_package(
        repo,
        pkg,
        task_id="taskflow-globs",
        profile=profile,
        f2p_selectors=["tests/test_scoped.py"],
        p2p_selectors=["tests/test_core_p2p.py"],
        strip_config=StripConfig(
            min_files=1,
            min_units=1,
            min_stripped_lines=5,
            strip_globs=("src/taskflow/core.py",),
            whitebox_policy="flag",
        ),
    )
    meta = json.loads((pkg / "source.json").read_text(encoding="utf-8"))
    # strip_globs must lock stripping strictly to core.py (excluding retry.py)
    assert meta["source_paths"] == ["src/taskflow/core.py"]
    assert meta["stripped_summary"]["strip_globs"] == ["src/taskflow/core.py"]

    # self._run_helper must NOT be flagged; sched._completed MUST still be flagged!
    wb = meta["whitebox_couplings"]
    assert wb["clean_checks"] == ["tests/test_scoped.py::TestScoped::test_clean_using_test_helper"]
    assert wb["coupled_checks"] == ["tests/test_scoped.py::TestScoped::test_whitebox_source_attr"]

