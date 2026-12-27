"""Tests for unified multi-agent parallel review, voter denoising, and risk tiering."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from stoiceval_live.adapters.llm import CallableLLMProvider, TurnResult
from stoiceval_live.adapters.solver import FunctionSolverAdapter
from stoiceval_live.cli import _build_parser
from stoiceval_live.config import EngineConfig, RepoProfile
from stoiceval_live.engine.pipeline import LiveEvalPipeline
from stoiceval_live.engine.review_pipeline import (
    review_pr_package_multi_agent,
    run_multi_agent_review_eval,
)
from stoiceval_live.package.packager import (
    build_task_package,
    export_blind_release,
    export_harbor_task,
)
from stoiceval_live.package.review_packager import build_review_package
from stoiceval_live.runtime.verifier import LocalPytestVerifier
from stoiceval_live.select.review_miner import ReviewAnchor, ReviewSnapshotCandidate
from stoiceval_live.supervision.multi_agent import (
    FINDER_SCHEMA,
    VOTER_SCHEMA,
    FinderLens,
    aggregate_voted_findings,
    assess_pr_review_risk,
    assess_task_risk,
    deduplicate_findings,
    load_repo_review_guidelines,
    run_multi_agent_review_panel,
)
from stoiceval_live.supervision.review_gates import (
    supervise_review_batch,
    supervise_review_package,
)
from stoiceval_live.utils import atomic_write_json


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _make_task_pkg(
    tmp_path: Path,
    *,
    name: str = "calc-1",
    repo_name: str = "acme/calc",
    source_paths: list[str] | None = None,
    whitebox_couplings: list[dict[str, Any]] | None = None,
    hardware: str = "cpu",
    task_mode: str = "feature_contract",
) -> Path:
    repo = tmp_path / f"repo_{name}"
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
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
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=Dev", "-c", "user.email=dev@example.com", "commit", "-qm", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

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
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=Dev", "-c", "user.email=dev@example.com", "commit", "-qm", "fix")
    merge_sha = _git(repo, "rev-parse", "HEAD")

    task_dir = tmp_path / "pkg" / name
    task_dir.mkdir(parents=True)
    meta: dict[str, Any] = {
        "repo": repo_name,
        "number": 1,
        "pr": f"https://github.com/{repo_name}/pull/1",
        "base_commit": base_sha,
        "merge_commit": merge_sha,
        "source_glob": "src/calc/**",
        "source_paths": source_paths or ["src/calc/__init__.py"],
        "test_paths": ["tests/test_calc.py"],
        "python_roots": ["src"],
        "f2p_checks": ["tests/test_calc.py::test_upper_bound_and_nan"],
        "p2p_checks": ["tests/test_calc.py::test_negative_clamped"],
        "checks": [
            "tests/test_calc.py::test_upper_bound_and_nan",
            "tests/test_calc.py::test_negative_clamped",
        ],
        "task_mode": task_mode,
        "hardware": hardware,
        "timeout_sec": 60,
    }
    if whitebox_couplings is not None:
        meta["whitebox_couplings"] = whitebox_couplings
    atomic_write_json(task_dir / "source.json", meta)
    (task_dir / "instruction.md").write_text("Clamp values at max_rate.\n", encoding="utf-8")
    build_task_package(task_dir, repo)
    return task_dir


def _make_pr_review_pkg(
    tmp_path: Path,
    *,
    name: str,
    pr_number: int,
    label: str,
    title: str = "Fix core logic",
    body: str = "Updates core behavior",
    file_rel: str = "src/core.py",
    base_code: str = "def compute(x: int) -> int:\n    return x + 1\n",
    head_code: str = "def compute(x: int) -> int:\n    return x + 2\n",
    hardware: str = "cpu",
    anchors: list[ReviewAnchor] | None = None,
    review_md: str | None = None,
) -> Path:
    repo = tmp_path / f"pr_src_{name}"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    target = repo / file_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(base_code, encoding="utf-8")
    if review_md is not None:
        (repo / "REVIEW.md").write_text(review_md, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    target.write_text(head_code, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "pr change")
    head_sha = _git(repo, "rev-parse", "HEAD")

    cand = ReviewSnapshotCandidate(
        repo="pytest-dev/pytest",
        pr_number=pr_number,
        label=label,
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-01-02T00:00:00Z",
        title=title,
        body=body,
        changed_files=[file_rel],
        hardware=hardware,
        anchors=anchors or [],
    )
    return build_review_package(cand, repo, tmp_path / f"pr_pkg_{name}")


def test_repo_profile_review_fields_and_guidelines_loading(tmp_path: Path) -> None:
    ext_guide = tmp_path / "CUSTOM_REVIEW.md"
    ext_guide.write_text("Flag missing NaN checks as blocking.", encoding="utf-8")
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "REVIEW.md").write_text("Cap nits at 1 per PR.", encoding="utf-8")

    prof = RepoProfile(
        repo="acme/calc",
        source_prefix="src/calc/",
        allowed_prefixes=("src/calc/",),
        test_prefix="tests/",
        review_depth="deep",
        sensitive_path_globs=("src/calc/billing/**",),
        skip_review_globs=("src/calc/generated/**",),
        review_guidelines="Require explicit error contracts.",
        review_guidelines_path=str(ext_guide),
        max_nits=1,
    )
    roundtrip = RepoProfile.from_dict(prof.to_dict())
    assert roundtrip.review_depth == "deep"
    assert roundtrip.sensitive_path_globs == ("src/calc/billing/**",)
    assert roundtrip.skip_review_globs == ("src/calc/generated/**",)
    assert roundtrip.review_guidelines == "Require explicit error contracts."
    assert roundtrip.review_guidelines_path == str(ext_guide)
    assert roundtrip.max_nits == 1

    merged = load_repo_review_guidelines(roundtrip, repo_root=repo_root)
    assert "Require explicit error contracts." in merged
    assert "Flag missing NaN checks as blocking." in merged
    assert "Cap nits at 1 per PR." in merged


def test_engine_config_from_env_parses_multi_agent_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STOICEVAL_MULTI_AGENT_REVIEW", "true")
    monkeypatch.setenv("STOICEVAL_REVIEW_DEPTH", "deep")
    monkeypatch.setenv("STOICEVAL_REVIEW_FINDER_MODELS", "m-finder-1, m-finder-2")
    monkeypatch.setenv("STOICEVAL_REVIEW_VOTER_MODELS", "m-voter-1")
    monkeypatch.setenv("STOICEVAL_REVIEW_VOTER_COUNT", "3")
    monkeypatch.setenv("STOICEVAL_REVIEW_VOTER_QUORUM", "2")
    monkeypatch.setenv("STOICEVAL_REVIEW_MAX_WORKERS", "4")
    monkeypatch.setenv("STOICEVAL_REVIEW_MAX_NITS", "1")

    cfg = EngineConfig.from_env()
    assert cfg.enable_multi_agent_review is True
    assert cfg.review_depth == "deep"
    assert cfg.review_finder_models == ("m-finder-1", "m-finder-2")
    assert cfg.review_voter_models == ("m-voter-1",)
    assert cfg.review_voter_count == 3
    assert cfg.review_voter_quorum == 2
    assert cfg.review_max_workers == 4
    assert cfg.review_max_nits == 1


def test_risk_assessment_tiers_overrides_and_skip_globs(tmp_path: Path) -> None:
    pkg = _make_task_pkg(tmp_path, name="risk1", task_mode="feature_contract")

    # Quick: 1 small file, feature_contract, no ambiguities
    quick_ev = {
        "baseline": {"verdict": "fail"},
        "gold": {"verdict": "pass"},
        "blind_probe": {"contract_ambiguities": [], "confidence": "high"},
    }
    r_quick = assess_task_risk(pkg, quick_ev)
    assert r_quick.tier == "quick"

    # Standard: bugfix_symptom escalates out of quick
    pkg_bug = _make_task_pkg(tmp_path, name="risk_bug", task_mode="bugfix_symptom")
    r_std = assess_task_risk(pkg_bug, quick_ev)
    assert r_std.tier == "standard"

    # Deep: weak_verifier, whitebox_couplings, sensitive path, and custom repo override
    r_weak = assess_task_risk(pkg, {**quick_ev, "redteam": {"weak_verifier": True}})
    assert r_weak.tier == "deep"
    assert "redteam_weak_verifier" in r_weak.reasons

    pkg_wb = _make_task_pkg(
        tmp_path,
        name="risk_wb",
        whitebox_couplings=[{"test": "t1", "symbol": "_helper"}],
    )
    assert assess_task_risk(pkg_wb, quick_ev).tier == "deep"

    # Sensitive path + skip_review_globs suppression on PR review risk
    prof = RepoProfile(
        repo="acme/demo",
        source_prefix="src/",
        allowed_prefixes=("src/",),
        test_prefix="tests/",
        sensitive_path_globs=("src/core/billing/**",),
        skip_review_globs=("src/core/billing/generated.py",),
    )
    pr_sensitive = assess_pr_review_risk(
        changed_files=["src/core/billing/charge.py"],
        patch_text="+x = 1\n",
        repo_profile=prof,
    )
    assert pr_sensitive.tier == "deep"
    assert pr_sensitive.matched_sensitive_paths == ["src/core/billing/charge.py"]

    pr_skipped = assess_pr_review_risk(
        changed_files=["src/core/billing/generated.py"],
        patch_text="+x = 1\n",
        repo_profile=prof,
    )
    assert pr_skipped.tier == "quick"
    assert pr_skipped.matched_sensitive_paths == []

    # Reverted curation label escalates to deep; config override beats repo override
    pr_reverted = assess_pr_review_risk(
        changed_files=["src/a.py"],
        patch_text="+x = 1\n",
        label="reverted",
    )
    assert pr_reverted.tier == "deep"
    pr_forced_quick = assess_pr_review_risk(
        changed_files=["src/a.py"],
        patch_text="+x = 1\n",
        label="reverted",
        repo_profile=RepoProfile(
            repo="acme/demo",
            source_prefix="src/",
            allowed_prefixes=("src/",),
            test_prefix="tests/",
            review_depth="standard",
        ),
        depth_override="quick",
    )
    assert pr_forced_quick.tier == "quick"
    assert pr_forced_quick.override_source == "config"


def test_dedup_quorum_and_parallel_panel_fast_path() -> None:
    raw = [
        {
            "id": "a1",
            "lens": "correctness",
            "severity": "nit",
            "category": "correctness",
            "path": "repo/src/core.py",
            "line": 10,
            "summary": "Missing null check before indexing items list",
            "evidence": "items[0] fails when items is empty",
            "suggested_action": "Guard empty items",
        },
        {
            "id": "b1",
            "lens": "regression",
            "severity": "blocking",
            "category": "correctness",
            "path": "./src/core.py",
            "line": 12,
            "summary": "Missing null check before indexing items list",
            "evidence": "items[0] raises IndexError on empty items list",
            "suggested_action": "Check if not items",
        },
        {
            "id": "c1",
            "lens": "style",
            "severity": "nit",
            "category": "style",
            "path": "src/other.py",
            "line": 3,
            "summary": "Rename tmp variable",
            "evidence": "tmp is vague",
            "suggested_action": "Rename",
        },
        {
            "id": "c2",
            "lens": "style",
            "severity": "nit",
            "category": "style",
            "path": "src/other.py",
            "line": 20,
            "summary": "Sort imports alphabetically",
            "evidence": "imports unsorted",
            "suggested_action": "Sort",
        },
        {
            "id": "p1",
            "lens": "correctness",
            "severity": "pre_existing",
            "category": "correctness",
            "path": "src/legacy.py",
            "line": 1,
            "summary": "Legacy unused import",
            "evidence": "pre-existing",
            "suggested_action": "Ignore",
        },
    ]
    deduped = deduplicate_findings(raw)
    assert len(deduped) == 4
    assert deduped[0]["id"] == "F1"
    assert deduped[0]["severity"] == "blocking"
    assert deduped[0]["corroborated_by"] == ["correctness", "regression"]

    # 2/3 majority quorum confirms F1; max_nits=1 caps nits
    ballots = [
        {"F1": {"verdict": "confirm", "adjusted_severity": "blocking", "reason": "real crash"}},
        {"F1": {"verdict": "confirm", "adjusted_severity": "blocking", "reason": "reproduced"}},
        {"F1": {"verdict": "reject", "adjusted_severity": "nit", "reason": "disagree"}},
    ]
    agg = aggregate_voted_findings(deduped, ballots, voter_count=3, max_nits=1)
    assert agg["quorum"] == 2
    assert len(agg["confirmed_blocking"]) == 1
    assert agg["confirmed_blocking"][0]["votes_for"] == 2
    assert len(agg["nits"]) == 1
    assert len(agg["pre_existing"]) == 1

    # Zero-voter fast-path when all finders return no blocking issues
    call_count = {"finders": 0, "voters": 0}
    lock = threading.Lock()

    def clean_handler(prompt: str, _inst: str, schema: dict, _model: str) -> dict:
        data = json.loads(prompt)
        with lock:
            if set(schema["required"]) == set(FINDER_SCHEMA["required"]):
                call_count["finders"] += 1
                return {"lens": data["lens"], "no_issues": True, "findings": []}
            call_count["voters"] += 1
            return {"votes": []}

    lenses = [
        FinderLens(name="l1", instructions="i1"),
        FinderLens(name="l2", instructions="i2"),
        FinderLens(name="l3", instructions="i3"),
    ]
    panel = run_multi_agent_review_panel(
        payload={"ctx": "clean"},
        lenses=lenses,
        voter_instructions="vote",
        llm=CallableLLMProvider(clean_handler),
        default_model="m-base",
        tier="deep",
        finder_models=("m-f1", "m-f2"),
        voter_models=("m-v1", "m-v2"),
        max_workers=3,
    )
    assert call_count["finders"] == 3
    assert call_count["voters"] == 0
    assert panel.confirmed_blocking == []
    assert [f["model"] for f in panel.finders_run] == ["m-f1", "m-f2", "m-f1"]


def test_track1_end_to_end_multi_agent_quick_standard_and_deep(tmp_path: Path) -> None:
    # 1. Standard multi-agent: Finder flags ambiguity + nit -> Voter filters nit -> revise -> deterministic accept
    task_std = _make_task_pkg(tmp_path / "std", name="calc-std", task_mode="bugfix_symptom")
    lock = threading.Lock()
    stats = {"finders": 0, "voters": 0, "synthesizers": 0, "models_seen": set()}

    def make_handler() -> Any:
        def handler(prompt: str, _inst: str, schema: dict, model: str) -> dict:
            req = set(schema.get("required") or [])
            if req == {"decision", "instruction", "counterexample", "mutation", "pytest"}:
                return {
                    "decision": "draft",
                    "instruction": "Update `calc.clamp_rate` so values above `max_rate` are capped.",
                    "counterexample": "Caps upper bound but omits NaN ValueError.",
                    "mutation": {
                        "path": "src/calc/__init__.py",
                        "before": "    if math.isnan(value):\n        raise ValueError('value must not be NaN')\n",
                        "after": "",
                    },
                    "pytest": "",
                }
            if req == {"strategy", "description", "edits"}:
                return {
                    "strategy": "partial_fix",
                    "description": "Caps without NaN check.",
                    "edits": [
                        {
                            "path": "src/calc/__init__.py",
                            "before": "    return value",
                            "after": "    return min(value, max_rate)",
                        }
                    ],
                }
            if req == {"files_to_read", "grep_patterns"}:
                return {"files_to_read": ["src/calc/__init__.py"], "grep_patterns": ["clamp_rate"]}
            if req == {
                "entry_points",
                "expected_behaviors",
                "contract_ambiguities",
                "localization_effort",
                "confidence",
            }:
                payload = json.loads(prompt)
                has_nan = "NaN" in payload["instruction"]
                return {
                    "entry_points": ["calc.clamp_rate(value: float, max_rate: float = 10.0) -> float"],
                    "expected_behaviors": ["Clamp > max_rate"],
                    "contract_ambiguities": [] if has_nan else ["NaN behavior unspecified"],
                    "localization_effort": ["Inspect clamp_rate"],
                    "confidence": "high" if has_nan else "medium",
                }
            if req == set(FINDER_SCHEMA["required"]):
                payload = json.loads(prompt)
                with lock:
                    stats["finders"] += 1
                    stats["models_seen"].add(model)
                has_nan = "NaN" in payload["instruction.md"]
                if payload["lens"] == "contract_fairness" and not has_nan:
                    return {
                        "lens": "contract_fairness",
                        "no_issues": False,
                        "findings": [
                            {
                                "id": "cf1",
                                "severity": "blocking",
                                "category": "contract_ambiguity",
                                "path": "instruction.md",
                                "line": 1,
                                "summary": "Spec omits ValueError contract on NaN input",
                                "evidence": "tests.patch asserts pytest.raises(ValueError) on NaN",
                                "suggested_action": "Document ValueError on NaN",
                            },
                            {
                                "id": "cf2",
                                "severity": "blocking",
                                "category": "style",
                                "path": "instruction.md",
                                "line": 1,
                                "summary": "Could use bullet list formatting",
                                "evidence": "Single sentence prose",
                                "suggested_action": "Format as bullets",
                            },
                        ],
                    }
                return {"lens": payload["lens"], "no_issues": True, "findings": []}
            if req == set(VOTER_SCHEMA["required"]):
                payload = json.loads(prompt)
                with lock:
                    stats["voters"] += 1
                    stats["models_seen"].add(model)
                votes = []
                for cand in payload["candidate_findings"]:
                    if cand["category"] == "style":
                        votes.append(
                            {
                                "finding_id": cand["id"],
                                "verdict": "downgrade_nit",
                                "adjusted_severity": "nit",
                                "reason": "Pure formatting preference",
                            }
                        )
                    else:
                        votes.append(
                            {
                                "finding_id": cand["id"],
                                "verdict": "confirm",
                                "adjusted_severity": "blocking",
                                "reason": "Verified against tests.patch NaN assertion",
                            }
                        )
                return {"votes": votes}
            if req == {"decision", "findings", "improvements", "revised_instruction"}:
                payload = json.loads(prompt)
                with lock:
                    stats["synthesizers"] += 1
                if "confirmed_blocking" in payload:
                    assert len(payload["confirmed_blocking"]) == 1
                    assert payload["confirmed_blocking"][0]["category"] == "contract_ambiguity"
                    return {
                        "decision": "revise",
                        "findings": ["Missing NaN ValueError contract"],
                        "improvements": ["Specify ValueError when value is NaN"],
                        "revised_instruction": (
                            "Update `calc.clamp_rate`:\n"
                            "- Return `0.0` for negative values.\n"
                            "- Cap values above `max_rate` at `max_rate`.\n"
                            "- Raise `ValueError` when `value` is `NaN`."
                        ),
                    }
                # Quick single-pass branch
                return {
                    "decision": "accept",
                    "findings": ["Quick review passed"],
                    "improvements": [],
                    "revised_instruction": None,
                }
            if req == {"classification", "score_eligible", "evidence", "recommended_action"}:
                return {
                    "classification": "MODEL_FAILURE",
                    "score_eligible": True,
                    "evidence": ["Solver missed NaN ValueError"],
                    "recommended_action": "freeze",
                }
            raise AssertionError(f"Unexpected schema: {req}")

        return handler

    def good_solver(workspace: Path, _attempt: Path) -> None:
        (workspace / "src" / "calc" / "__init__.py").write_text(
            "import math\n\n"
            "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
            "    if math.isnan(value):\n"
            "        raise ValueError('NaN')\n"
            "    if value < 0:\n"
            "        return 0.0\n"
            "    return min(value, max_rate)\n",
            encoding="utf-8",
        )

    def partial_solver(workspace: Path, _attempt: Path) -> None:
        (workspace / "src" / "calc" / "__init__.py").write_text(
            "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
            "    if value < 0:\n"
            "        return 0.0\n"
            "    return min(value, max_rate)\n",
            encoding="utf-8",
        )

    cfg_std = EngineConfig(
        enable_multi_agent_review=True,
        review_depth="standard",
        review_finder_models=("finder-a", "finder-b"),
        review_voter_models=("voter-a",),
    )
    verifier = LocalPytestVerifier()
    out_std = tmp_path / "out_std"
    pipe_std = LiveEvalPipeline(
        config=cfg_std,
        llm=CallableLLMProvider(make_handler()),
        verifier=verifier,
        solvers=[
            FunctionSolverAdapter("s-good", good_solver),
            FunctionSolverAdapter("s-bad", partial_solver),
        ],
    )
    res_std = pipe_std.process_task(task_std, out_std)
    assert res_std["status"] == "evaluated"
    assert stats["finders"] == 6  # 2 review rounds * 3 lenses
    assert stats["voters"] == 1  # only rev 0 had blocking candidates; rev 1 skipped voters
    assert stats["synthesizers"] == 1  # rev 1 deterministically accepted without synthesizer
    assert {"finder-a", "finder-b", "voter-a"} <= stats["models_seen"]

    review_rec = json.loads(Path(res_std["review"]).read_text(encoding="utf-8"))
    assert review_rec["synthesizer_skipped"] is True
    assert review_rec["multi_agent"]["tier"] == "standard"

    index_path = out_std / "index.json"
    atomic_write_json(index_path, {"models": ["s-good", "s-bad"], "tasks": [res_std]})
    export_blind_release(index_path, "calc-std", tmp_path / "blind_std", verifier_salt=verifier.identity)
    export_harbor_task(Path(res_std["release"]), tmp_path / "harbor_std")

    # 2. Quick single-pass mode
    stats["finders"] = 0
    stats["voters"] = 0
    stats["synthesizers"] = 0
    task_quick = _make_task_pkg(tmp_path / "quick", name="calc-quick", task_mode="feature_contract")
    cfg_quick = EngineConfig(enable_multi_agent_review=True, review_depth="quick")
    pipe_quick = LiveEvalPipeline(
        config=cfg_quick,
        llm=CallableLLMProvider(make_handler()),
        verifier=verifier,
    )
    res_quick = pipe_quick.process_task(task_quick, tmp_path / "out_quick", prepare_only=True)
    assert res_quick["status"] == "approved"
    assert stats["finders"] == 0
    assert stats["synthesizers"] == 1
    q_rec = json.loads(Path(res_quick["review"]).read_text(encoding="utf-8"))
    assert q_rec["multi_agent"]["mode"] == "quick_single_pass"


def test_track2a_supervise_multi_agent_curation_cache_and_batch(tmp_path: Path) -> None:
    pkg_clean = _make_pr_review_pkg(
        tmp_path,
        name="clean",
        pr_number=101,
        label="merge_ready",
        body="Clean change with no spoilers.",
    )
    pkg_spoiler = _make_pr_review_pkg(
        tmp_path,
        name="spoiler",
        pr_number=102,
        label="reverted",
        body="Merged in main and later reverted.",
    )
    clean_tid = json.loads((pkg_clean / "ground_truth.json").read_text(encoding="utf-8"))["task_id"]
    spoiler_tid = json.loads((pkg_spoiler / "ground_truth.json").read_text(encoding="utf-8"))["task_id"]
    manifest = {
        "total": 2,
        "succeeded": 2,
        "failed": 0,
        "tasks": [
            {"task_id": clean_tid, "repo": "pytest-dev/pytest", "label": "merge_ready", "status": "ok", "package_dir": str(pkg_clean)},
            {"task_id": spoiler_tid, "repo": "pytest-dev/pytest", "label": "reverted", "status": "ok", "package_dir": str(pkg_spoiler)},
        ],
    }
    packages_dir = tmp_path / "pkgs_root"
    packages_dir.mkdir()
    atomic_write_json(packages_dir / "manifest.json", manifest)

    lock = threading.Lock()
    calls = {"finder": 0, "voter": 0, "synth": 0, "single": 0}

    class _MockLLM:
        def structured_turn(
            self,
            *,
            prompt: str,
            instructions: str,
            output_schema: dict[str, Any],
            model: str,
            effort: str = "high",
            timeout_sec: int = 240,
        ) -> TurnResult:
            payload = json.loads(prompt)
            req = set(output_schema.get("required") or [])
            with lock:
                if req == set(FINDER_SCHEMA["required"]):
                    calls["finder"] += 1
                    tid = payload.get("task_id")
                    if tid == clean_tid and payload["lens"] == "blind_hygiene":
                        return TurnResult(
                            data={
                                "lens": "blind_hygiene",
                                "no_issues": False,
                                "findings": [
                                    {
                                        "id": "n1",
                                        "severity": "blocking",
                                        "category": "nit",
                                        "path": "PR_CONTEXT.md",
                                        "line": 1,
                                        "summary": "Title could be slightly more descriptive",
                                        "evidence": "Short PR title",
                                        "suggested_action": "Rephrase",
                                    }
                                ],
                            },
                            usage={"total_tokens": 10},
                        )
                    if tid == spoiler_tid and payload["lens"] == "blind_hygiene":
                        return TurnResult(
                            data={
                                "lens": "blind_hygiene",
                                "no_issues": False,
                                "findings": [
                                    {
                                        "id": "s1",
                                        "severity": "blocking",
                                        "category": "leakage",
                                        "path": "PR_CONTEXT.md",
                                        "line": 5,
                                        "summary": "Outcome spoiler mentions PR was merged and reverted",
                                        "evidence": "Merged in main and later reverted.",
                                        "suggested_action": "Strip outcome spoiler",
                                    }
                                ],
                            },
                            usage={"total_tokens": 15},
                        )
                    return TurnResult(data={"lens": payload["lens"], "no_issues": True, "findings": []}, usage={"total_tokens": 5})

                if req == set(VOTER_SCHEMA["required"]):
                    calls["voter"] += 1
                    votes = []
                    for c in payload["candidate_findings"]:
                        if c["category"] == "nit":
                            votes.append(
                                {
                                    "finding_id": c["id"],
                                    "verdict": "downgrade_nit",
                                    "adjusted_severity": "nit",
                                    "reason": "Subjective title nit",
                                }
                            )
                        else:
                            votes.append(
                                {
                                    "finding_id": c["id"],
                                    "verdict": "confirm",
                                    "adjusted_severity": "blocking",
                                    "reason": "Direct outcome spoiler in PR_CONTEXT.md",
                                }
                            )
                    return TurnResult(data={"votes": votes}, usage={"total_tokens": 8})

                if "confirmed_blocking" in payload:
                    calls["synth"] += 1
                    return TurnResult(
                        data={
                            "decision": "revise",
                            "findings": ["Outcome spoiler in PR_CONTEXT.md"],
                            "improvements": ["Remove merged/reverted outcome language"],
                            "revised_instruction": "# Pull Request Review Task\n\nUpdates core behavior.",
                        },
                        usage={"total_tokens": 12},
                    )

                calls["single"] += 1
                return TurnResult(
                    data={
                        "decision": "accept",
                        "findings": ["Legacy single pass ok"],
                        "improvements": [],
                        "revised_instruction": None,
                    },
                    usage={"total_tokens": 5},
                )

    llm = _MockLLM()
    # First run single-agent on pkg_clean -> caches without multi_agent
    rec_single = supervise_review_package(pkg_clean, llm=llm, model="m1", effort="low", multi_agent=False)
    assert rec_single["decision"] == "accept"
    assert calls["single"] == 1

    # Toggling multi_agent=True must invalidate cache
    rec_ma = supervise_review_package(
        pkg_clean,
        llm=llm,
        model="m1",
        effort="low",
        multi_agent=True,
        review_depth="standard",
    )
    assert rec_ma["decision"] == "accept"
    assert rec_ma["multi_agent"]["filtered_noise_count"] == 1
    assert rec_ma["multi_agent"]["confirmed_blocking_count"] == 0
    assert calls["finder"] == 3
    assert calls["voter"] == 1
    assert calls["synth"] == 0

    # Batch run across both packages with apply_revisions=True
    batch = supervise_review_batch(
        packages_dir,
        llm=llm,
        model="m1",
        effort="low",
        multi_agent=True,
        review_depth="auto",
        apply_revisions=True,
        workers=2,
        out_path=tmp_path / "sup_batch.json",
    )
    assert batch["counts"]["accept"] == 1
    assert batch["counts"]["revise"] == 1
    assert batch["by_risk_tier"]["quick"] == 1
    assert batch["by_risk_tier"]["deep"] == 1
    assert batch["multi_agent_stats"]["confirmed_blocking_total"] >= 1
    assert "reverted" not in (pkg_spoiler / "blind" / "PR_CONTEXT.md").read_text(encoding="utf-8").lower()


def test_track2b_blind_multi_agent_pr_review_eval_and_poc(tmp_path: Path) -> None:
    pkg_clean = _make_pr_review_pkg(
        tmp_path,
        name="clean_eval",
        pr_number=201,
        label="merge_ready",
        base_code="def mul(a: int, b: int) -> int:\n    return a * b\n",
        head_code="def mul(a: int, b: int) -> int:\n    if a == 0 or b == 0:\n        return 0\n    return a * b\n",
        review_md="Do not block on formatting or variable naming.",
    )
    pkg_buggy = _make_pr_review_pkg(
        tmp_path,
        name="buggy_eval",
        pr_number=202,
        label="reverted",
        file_rel="calc.py",
        base_code="def add(a: int, b: int) -> int:\n    return a + b\n",
        head_code="def add(a: int, b: int) -> int:\n    return a - b\n",
        anchors=[ReviewAnchor(path="calc.py", line=2, summary="subtracts instead of adds")],
    )

    clean_eval_tid = json.loads((pkg_clean / "ground_truth.json").read_text(encoding="utf-8"))["task_id"]
    buggy_eval_tid = json.loads((pkg_buggy / "ground_truth.json").read_text(encoding="utf-8"))["task_id"]
    packages_dir = tmp_path / "eval_pkgs"
    packages_dir.mkdir()
    atomic_write_json(
        packages_dir / "manifest.json",
        {
            "total": 2,
            "succeeded": 2,
            "failed": 0,
            "tasks": [
                {"task_id": clean_eval_tid, "repo": "pytest-dev/pytest", "label": "merge_ready", "status": "ok", "package_dir": str(pkg_clean)},
                {"task_id": buggy_eval_tid, "repo": "pytest-dev/pytest", "label": "reverted", "status": "ok", "package_dir": str(pkg_buggy)},
            ],
        },
    )

    seen_prompts: list[str] = []
    lock = threading.Lock()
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

    class _BlindEvalLLM:
        def structured_turn(
            self,
            *,
            prompt: str,
            instructions: str,
            output_schema: dict[str, Any],
            model: str,
            effort: str = "high",
            timeout_sec: int = 240,
        ) -> TurnResult:
            with lock:
                seen_prompts.append(prompt)
            payload = json.loads(prompt)
            req = set(output_schema.get("required") or [])
            if req == set(FINDER_SCHEMA["required"]):
                patch_text = payload["pr_patch_excerpt"]
                if "return a - b" in patch_text and payload["lens"] == "correctness_and_regression":
                    return TurnResult(
                        data={
                            "lens": payload["lens"],
                            "no_issues": False,
                            "findings": [
                                {
                                    "id": "bug1",
                                    "severity": "blocking",
                                    "category": "correctness",
                                    "path": "calc.py",
                                    "line": 2,
                                    "summary": "add() subtracts b instead of adding",
                                    "evidence": "+    return a - b",
                                    "suggested_action": "Restore a + b",
                                }
                            ],
                        },
                        usage={"total_tokens": 20},
                    )
                if "mul(" in patch_text and payload["lens"] == "architecture_and_performance":
                    # Speculative false positive that Voters should reject
                    return TurnResult(
                        data={
                            "lens": payload["lens"],
                            "no_issues": False,
                            "findings": [
                                {
                                    "id": "fp1",
                                    "severity": "blocking",
                                    "category": "performance",
                                    "path": "src/core.py",
                                    "line": 2,
                                    "summary": "Unnecessary early return branch",
                                    "evidence": "if a == 0 or b == 0",
                                    "suggested_action": "Remove branch",
                                }
                            ],
                        },
                        usage={"total_tokens": 10},
                    )
                return TurnResult(data={"lens": payload["lens"], "no_issues": True, "findings": []}, usage={"total_tokens": 5})

            if req == set(VOTER_SCHEMA["required"]):
                votes = []
                for c in payload["candidate_findings"]:
                    if "subtracts" in c["summary"]:
                        votes.append(
                            {
                                "finding_id": c["id"],
                                "verdict": "confirm",
                                "adjusted_severity": "blocking",
                                "reason": "Confirmed arithmetic inversion in calc.py",
                            }
                        )
                    else:
                        votes.append(
                            {
                                "finding_id": c["id"],
                                "verdict": "reject",
                                "adjusted_severity": "nit",
                                "reason": "Harmless short-circuit, not a defect",
                            }
                        )
                return TurnResult(data={"votes": votes}, usage={"total_tokens": 10})

            return TurnResult(
                data={
                    "decision": "reject",
                    "confidence": 0.95,
                    "issues": [
                        {
                            "path": "calc.py",
                            "line": 2,
                            "category": "correctness",
                            "summary": "add() subtracts instead of adds",
                        }
                    ],
                    "poc_patch": poc_patch,
                    "poc_test_cmd": "python3 -c \"import test_poc; test_poc.test_add()\"",
                },
                usage={"total_tokens": 15},
            )

    llm = _BlindEvalLLM()
    # Direct blind call must never expose ground_truth fields and should accept clean PR after Voter filters FP
    verdict_clean, trace_clean = review_pr_package_multi_agent(
        pkg_clean,
        llm=llm,
        model="m-eval",
        review_depth="deep",
    )
    assert verdict_clean.decision == "merge_ready"
    assert trace_clean["multi_agent"]["synthesizer_skipped"] is True
    assert trace_clean["multi_agent"]["filtered_noise_count"] == 1
    assert all("reverted" not in p and "ground_truth" not in p for p in seen_prompts)
    assert any("Do not block on formatting" in p for p in seen_prompts)

    # Full eval run across clean + buggy packages with real PoC verification
    report = run_multi_agent_review_eval(
        packages_dir,
        llm=llm,
        model="m-eval",
        review_depth="deep",
        verify_poc=True,
        workers=2,
        out_path=tmp_path / "ma_eval_report.json",
    )
    assert report["mode"] == "multi-agent"
    assert report["summary"]["percentage_score"] == 100.0
    assert report["by_risk_tier"]["deep"] == 2
    by_id = {t["task_id"]: t for t in report["tasks"]}
    assert by_id[clean_eval_tid]["grade"]["false_positive_penalty"] == 0.0
    assert by_id[buggy_eval_tid]["poc_verified"] is True
    assert by_id[buggy_eval_tid]["grade"]["normalized_score"] == 100.0


def test_cli_parses_multi_agent_flags() -> None:
    parser = _build_parser()
    ns_cycle = parser.parse_args(
        ["cycle", "--repo", "pallets/click", "--multi-agent-review", "--review-depth", "deep", "--voter-count", "3"]
    )
    assert ns_cycle.multi_agent_review is True
    assert ns_cycle.review_depth == "deep"
    assert ns_cycle.voter_count == 3

    ns_sup = parser.parse_args(
        [
            "review-supervise",
            "--multi-agent",
            "--review-depth",
            "standard",
            "--finder-model",
            "f1",
            "--voter-model",
            "v1",
            "--voter-count",
            "2",
        ]
    )
    assert ns_sup.multi_agent is True
    assert ns_sup.review_depth == "standard"
    assert ns_sup.finder_model == ["f1"]
    assert ns_sup.voter_model == ["v1"]

    ns_eval = parser.parse_args(
        [
            "review-eval",
            "--model",
            "m1",
            "--mode",
            "multi-agent",
            "--review-depth",
            "deep",
            "--lang",
            "zh",
        ]
    )
    assert ns_eval.mode == "multi-agent"
    assert ns_eval.review_depth == "deep"
    assert ns_eval.lang == "zh"


def test_bilingual_zh_dedup_tiebreaker_caller_context_and_closed_loop_rework(tmp_path: Path) -> None:
    from stoiceval_live.author.authoring import author_task
    from stoiceval_live.engine.review_pipeline import _read_blind_tar_context
    from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore

    # 1. Bilingual Chinese deduplication: unrelated Chinese findings must NOT merge; duplicates DO merge & keep perspectives
    zh_raw = [
        {
            "id": "z1",
            "lens": "correctness",
            "severity": "blocking",
            "category": "correctness",
            "path": "src/core.py",
            "line": 10,
            "summary": "缺少空列表边界长度检查导致越界崩溃",
            "evidence": "当输入为空切片时首元素访问直接抛异常",
            "suggested_action": "补充空列表前置判空",
        },
        {
            "id": "z2",
            "lens": "security",
            "severity": "blocking",
            "category": "correctness",
            "path": "src/core.py",
            "line": 12,
            "summary": "并发写锁未释放存在死锁泄漏隐患",
            "evidence": "异常分支跳过了互斥锁释放逻辑",
            "suggested_action": "使用上下文管理器释放锁",
        },
        {
            "id": "z3",
            "lens": "regression",
            "severity": "blocking",
            "category": "correctness",
            "path": "src/core.py",
            "line": 11,
            "summary": "缺少空列表边界长度检查导致越界异常崩溃",
            "evidence": "输入为空切片时首元素访问触发越界错误",
            "suggested_action": "判空返回默认值",
        },
    ]
    zh_dedup = deduplicate_findings(zh_raw)
    assert len(zh_dedup) == 2
    assert zh_dedup[0]["corroborated_by"] == ["correctness", "regression"]
    assert len(zh_dedup[0]["perspectives"]) == 2

    # 2. Headless 1:1 split vote automatically invokes Tie-Breaker Voter (`voter_index == 2`)
    seen_voter_instructions: list[str] = []

    def tb_handler(prompt: str, inst: str, schema: dict[str, Any], _model: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        req = set(schema.get("required") or [])
        if req == set(FINDER_SCHEMA["required"]):
            if payload["lens"] == "l1":
                return {
                    "lens": "l1",
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "f1",
                            "severity": "blocking",
                            "category": "correctness",
                            "path": "src/core.py",
                            "line": 5,
                            "summary": "Division by zero on empty batch",
                            "evidence": "total / len(batch)",
                            "suggested_action": "Guard empty batch",
                        }
                    ],
                }
            return {"lens": payload["lens"], "no_issues": True, "findings": []}
        seen_voter_instructions.append(inst)
        v_idx = int(payload["voter_index"])
        verdict = "reject" if v_idx == 0 else "confirm"
        adj = "nit" if v_idx == 0 else "blocking"
        return {
            "votes": [
                {
                    "finding_id": payload["candidate_findings"][0]["id"],
                    "verdict": verdict,
                    "adjusted_severity": adj,
                    "reason": f"v{v_idx}:{verdict}",
                }
            ]
        }

    tb_panel = run_multi_agent_review_panel(
        payload={"ctx": "demo"},
        lenses=[FinderLens(name="l1", instructions="i1"), FinderLens(name="l2", instructions="i2")],
        voter_instructions="Base voter rule.",
        llm=CallableLLMProvider(tb_handler),
        default_model="m1",
        tier="deep",
        voter_count=2,
        max_workers=1,
        enable_tiebreaker=True,
    )
    assert len(tb_panel.voters_run) == 3
    assert tb_panel.voters_run[2]["tiebreaker"] is True
    assert len(tb_panel.confirmed_blocking) == 1
    assert any("Tie-Breaker" in s for s in seen_voter_instructions)

    # 3. Untouched caller context enrichment in `_read_blind_tar_context`
    repo = tmp_path / "caller_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "core.py").write_text("def compute_discount(x: int) -> int:\n    return x - 1\n", encoding="utf-8")
    (repo / "src" / "checkout.py").write_text(
        "from .core import compute_discount\n\ndef bill(total: int) -> int:\n    return compute_discount(total)\n",
        encoding="utf-8",
    )
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    b_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "core.py").write_text("def compute_discount(x: int) -> tuple[int, int]:\n    return (x - 1, 0)\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "pr")
    h_sha = _git(repo, "rev-parse", "HEAD")
    caller_pkg = build_review_package(
        ReviewSnapshotCandidate(
            repo="acme/shop",
            pr_number=88,
            label="request_changes",
            base_sha=b_sha,
            head_sha=h_sha,
            snapshot_ts="2026-01-02T00:00:00Z",
            title="Change discount return shape",
            body="Returns tuple",
            changed_files=["src/core.py"],
            anchors=[ReviewAnchor(path="src/core.py", line=1, summary="breaks checkout caller")],
        ),
        repo,
        tmp_path / "caller_pkg",
    )
    _, snippets = _read_blind_tar_context(
        caller_pkg / "blind" / "base.tar.gz",
        ["src/core.py"],
        pr_patch=(caller_pkg / "blind" / "pr.patch").read_text(encoding="utf-8"),
    )
    assert "src/core.py" in snippets
    assert "caller:src/checkout.py" in snippets
    assert "compute_discount(total)" in snippets["caller:src/checkout.py"]

    # 4. Skeptic `"uncertain"` must NOT pollute PitfallMemoryStore with fabricated `"label-from-nit"`
    mem = PitfallMemoryStore(tmp_path / "skeptic_mem")
    clean_pkg = _make_pr_review_pkg(tmp_path, name="sk_unc", pr_number=777, label="merge_ready")

    def sk_handler(_p: str, _i: str, _s: dict[str, Any], m: str) -> dict[str, Any]:
        if m == "sk-model":
            return {"decision": "uncertain", "reason": "Insufficient context to rule out edge case"}
        return {"decision": "accept", "findings": ["Looks ok"], "improvements": [], "revised_instruction": None}

    sk_rec = supervise_review_package(
        clean_pkg,
        llm=CallableLLMProvider(sk_handler),
        model="cur-model",
        skeptic_model="sk-model",
        memory=mem,
    )
    assert sk_rec["decision"] == "reject"
    assert mem.load_snapshot()["facts"] == {}

    # 5. `author_task` mutant-mismatch self-repair & Gate-4b `SPEC_AMBIGUITY` closed-loop rework
    t_pkg = _make_task_pkg(tmp_path / "rework_loop", name="calc-loop")
    call_state = {"author": 0, "arb": 0}

    def loop_handler(prompt: str, _inst: str, schema: dict[str, Any], _model: str) -> dict[str, Any]:
        req = set(schema.get("required") or [])
        if "drop_checks" in req:
            # Rework round triggered by post-trial SPEC_AMBIGUITY arbitration!
            payload = json.loads(prompt)
            assert payload["review_feedback"]["source"] == "post_trial_arbitration"
            return {
                "decision": "draft",
                "instruction": "Clamp `calc.clamp_rate` at `max_rate` and raise `ValueError` on `NaN`.",
                "counterexample": "Omits NaN ValueError",
                "mutation": None,
                "pytest": "",
                "drop_checks": [],
                "drop_required_modules": False,
            }
        if req == {"decision", "instruction", "counterexample", "mutation", "pytest"}:
            call_state["author"] += 1
            if call_state["author"] == 1:
                # Bad `mutation.before` on 1st attempt -> triggers self-repair retry without poisoning cache!
                return {
                    "decision": "draft",
                    "instruction": "Clamp `calc.clamp_rate` at `max_rate`.",
                    "counterexample": "Omits NaN check",
                    "mutation": {"path": "src/calc/__init__.py", "before": "NONEXISTENT_SNIPPET", "after": "pass"},
                    "pytest": "",
                }
            return {
                "decision": "draft",
                "instruction": "Clamp `calc.clamp_rate` at `max_rate`.",
                "counterexample": "Omits NaN check",
                "mutation": None,
                "pytest": "",
            }
        if req == {"decision", "findings", "improvements", "revised_instruction"}:
            return {"decision": "accept", "findings": ["Ok"], "improvements": [], "revised_instruction": None}
        if req == {"classification", "score_eligible", "evidence", "recommended_action"}:
            call_state["arb"] += 1
            if call_state["arb"] == 1:
                return {
                    "classification": "SPEC_AMBIGUITY",
                    "score_eligible": False,
                    "evidence": ["Spec omitted NaN ValueError requirement"],
                    "recommended_action": "rework_spec",
                }
            return {
                "classification": "MODEL_FAILURE",
                "score_eligible": True,
                "evidence": ["Spec now states NaN ValueError clearly"],
                "recommended_action": "freeze",
            }
        raise AssertionError(f"Unexpected schema: {req}")

    def spec_aware_solver(workspace: Path, _attempt: Path) -> None:
        spec_txt = (workspace / "TASK.md").read_text(encoding="utf-8")
        if "NaN" in spec_txt:
            code = (
                "import math\n"
                "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
                "    if math.isnan(value):\n        raise ValueError('NaN')\n"
                "    return 0.0 if value < 0 else min(value, max_rate)\n"
            )
        else:
            code = (
                "def clamp_rate(value: float, max_rate: float = 10.0) -> float:\n"
                "    return 0.0 if value < 0 else min(value, max_rate)\n"
            )
        (workspace / "src" / "calc" / "__init__.py").write_text(code, encoding="utf-8")

    approved_callbacks: list[dict[str, Any]] = []
    loop_pipe = LiveEvalPipeline(
        config=EngineConfig(
            enable_blind_probe=False,
            enable_redteam=False,
            strict_mutant=False,
            max_author_reworks=1,
        ),
        llm=CallableLLMProvider(loop_handler),
        verifier=LocalPytestVerifier(),
        solvers=[FunctionSolverAdapter("s-spec", spec_aware_solver)],
    )
    out_loop = loop_pipe.process_task(
        t_pkg,
        tmp_path / "loop_work",
        on_approved=approved_callbacks.append,
    )
    assert call_state["author"] == 2  # initial draft + 1 artifact self-repair
    assert call_state["arb"] == 1     # round 0 triggered SPEC_AMBIGUITY -> reworked -> round 1 solver passed!
    assert out_loop["score_eligible"] is True
    assert out_loop["models"]["s-spec"]["verdict"] == "pass"
    assert len(approved_callbacks) == 1  # fired ONLY after rework succeeded, not prematurely on round 0!
    _ = author_task
