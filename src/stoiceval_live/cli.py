"""Command-line interface for stoiceval-live."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

from stoiceval_live.adapters.llm import OpenAICompatibleProvider
from stoiceval_live.adapters.solver import CommandSolverAdapter, SolverAdapter
from stoiceval_live.config import EngineConfig, load_repo_profiles
from stoiceval_live.engine.cost_hillclimb import (
    ReviewAgentConfig,
    analyze_cost_pareto,
    load_pricing_table,
    render_cost_pareto_markdown,
    run_cost_hillclimb,
)
from stoiceval_live.engine.maintainer_pilot import analyze_pilot, archived_layout_audit, pilot_plan
from stoiceval_live.engine.memory_gate import (
    evaluate_memory_promotion,
    render_memory_gate_markdown,
    split_packages_temporally,
)
from stoiceval_live.engine.pipeline import CalibrationFailure, LiveEvalPipeline
from stoiceval_live.engine.review_compare import (
    compare_review_reports,
    render_comparison_markdown,
    run_single_vs_multi_compare,
)
from stoiceval_live.engine.review_diagnostics import (
    compute_noise_floor,
    diagnose_review_reports,
    render_diagnostics_markdown,
    render_noise_floor_markdown,
    run_effort_ladder_diagnose,
    run_noise_floor_eval,
)
from stoiceval_live.engine.review_pipeline import (
    build_fix_pairs,
    candidate_from_dict,
    mine_review_candidates,
    pack_review_candidates,
    reverify_review_report,
    run_codex_review_eval,
    run_multi_agent_review_eval,
)
from stoiceval_live.engine.review_release import RELEASE_SCHEMA, calibrate_witnesses, freeze_review, require_draft
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.packager import amend_checks, export_blind_release, export_harbor_task
from stoiceval_live.runtime.behavior import BehaviorLibrary
from stoiceval_live.runtime.review_grader import (
    ReviewVerdict,
    classify_poc_outcome,
    grade_review_verdict,
)
from stoiceval_live.runtime.sandbox_receipts import audit_files, load_run
from stoiceval_live.runtime.verifier import DockerPytestVerifier, LocalPytestVerifier
from stoiceval_live.select.regression import CoverageReverseIndex
from stoiceval_live.strip.stripper import (
    StripConfig,
    build_stripped_task_package,
    nominate_strip_targets_from_queue,
)
from stoiceval_live.supervision.hitl import (
    CheckpointHitlHandler,
    CliInteractiveHitlHandler,
    HitlHandler,
    HitlResponse,
    save_hitl_decision,
)
from stoiceval_live.supervision.protocol import (
    export_mermaid_sequence,
    load_messages,
    summarize_trace,
)
from stoiceval_live.runtime.review_smoke import smoke_review_packages
from stoiceval_live.supervision.review_gates import (
    arbitrate_review_reports,
    supervise_review_batch,
)
from stoiceval_live.supervision.review_probe import probe_latent_defects
from stoiceval_live.utils import UTC, atomic_write_json, atomic_write_text, copy_task_tree, task_fingerprint
from stoiceval_live.watch.queue import connect_queue, queue_status, scan_repository


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stoiceval-live",
        description="Self-verifying live GitHub PR benchmark engine with adversarial quality gates.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Scan merged PRs into the local SQLite queue.")
    scan_p.add_argument("--repo", action="append", required=True, help="owner/repo (repeatable)")
    scan_p.add_argument("--state", type=Path, default=Path(".stoiceval/state"))
    scan_p.add_argument("--bootstrap-days", type=int, default=15)

    status_p = sub.add_parser("status", help="Inspect queue counts, cursors, and task versions.")
    status_p.add_argument("--state", type=Path, default=Path(".stoiceval/state"))

    audit = sub.add_parser("coding-audit", help="Replay trusted Coding controls without model calls")
    audit.add_argument("--task-dir", type=Path, required=True, help="Existing private Coding package")
    audit.add_argument("--out", type=Path, required=True, help="New directory outside the package")
    audit.add_argument("--alternative", type=Path, action="append", default=[], help="Expected correct patch against base (repeatable)")
    audit.add_argument("--mutant", type=Path, action="append", default=[], help="Known wrong patch against base (repeatable)")
    audit.add_argument("--extra-checks", type=Path, help="Append a trusted pytest module to a private copy")
    backend = audit.add_mutually_exclusive_group()
    backend.add_argument("--python", type=Path, help="Local test Python path, for trusted tasks only")
    backend.add_argument("--image", help="Run in a network-disabled Docker image")

    cov_p = sub.add_parser(
        "index-coverage",
        help="Build Layer-3 dynamic coverage reverse index (`pytest --cov --cov-context=test`) for a repo checkout.",
    )
    cov_p.add_argument("--repo", required=True, help="owner/repo")
    cov_p.add_argument("--checkout", type=Path, required=True, help="Local git checkout of repo HEAD")
    cov_p.add_argument("--state", type=Path, default=Path(".stoiceval/state"))
    cov_p.add_argument("--profiles", type=Path, default=None)
    cov_p.add_argument("--timeout", type=int, default=600)

    cycle_p = sub.add_parser("cycle", help="Run one scan -> author -> supervise -> eval cycle.")
    cycle_p.add_argument("--repo", action="append", required=True, help="owner/repo (repeatable)")
    cycle_p.add_argument("--state", type=Path, default=Path(".stoiceval/state"))
    cycle_p.add_argument("--out", type=Path, default=Path(".stoiceval/out"))
    cycle_p.add_argument("--profiles", type=Path, default=None, help="Optional repo profiles JSON")
    cycle_p.add_argument("--per-repo", type=int, default=1)
    cycle_p.add_argument("--bootstrap-days", type=int, default=15)
    cycle_p.add_argument("--prepare-only", action="store_true", help="Stop after freezing approved tasks")
    cycle_p.add_argument("--docker", action="store_true", help="Use network-disabled Docker verifier")
    cycle_p.add_argument(
        "--solver",
        action="append",
        default=[],
        help="Solver spec as 'name=command template with {workspace} {task_file}' (repeatable)",
    )
    cycle_p.add_argument(
        "--multi-agent-review",
        action="store_true",
        help="Enable risk-tiered multi-agent Finder+Voter task supervision",
    )
    cycle_p.add_argument(
        "--review-depth",
        choices=("auto", "quick", "standard", "deep"),
        default=None,
        help="Override task supervision review depth (implies --multi-agent-review)",
    )
    cycle_p.add_argument(
        "--voter-count",
        type=int,
        default=None,
        help="Number of independent Voters for deep multi-agent task review",
    )

    follow_p = sub.add_parser("follow", help="Continuously follow repositories and produce tasks.")
    follow_p.add_argument("--repo", action="append", required=True)
    follow_p.add_argument("--state", type=Path, default=Path(".stoiceval/state"))
    follow_p.add_argument("--out", type=Path, default=Path(".stoiceval/out"))
    follow_p.add_argument("--profiles", type=Path, default=None)
    follow_p.add_argument("--interval", type=int, default=900, help="Polling interval in seconds")
    follow_p.add_argument("--per-repo", type=int, default=2)
    follow_p.add_argument("--bootstrap-days", type=int, default=15)
    follow_p.add_argument("--prepare-only", action="store_true")
    follow_p.add_argument("--docker", action="store_true")
    follow_p.add_argument("--solver", action="append", default=[])
    for command in (cycle_p, follow_p):
        command.add_argument("--solver-image", help="Run the solver offline in this local Docker image; also enables Docker grading")
    follow_p.add_argument(
        "--multi-agent-review",
        action="store_true",
        help="Enable risk-tiered multi-agent Finder+Voter task supervision",
    )
    follow_p.add_argument(
        "--review-depth",
        choices=("auto", "quick", "standard", "deep"),
        default=None,
        help="Override task supervision review depth (implies --multi-agent-review)",
    )
    follow_p.add_argument(
        "--voter-count",
        type=int,
        default=None,
        help="Number of independent Voters for deep multi-agent task review",
    )

    exp_p = sub.add_parser("export-blind", help="Export an approved release as a blind workspace.")
    exp_p.add_argument("index", type=Path)
    exp_p.add_argument("task_id")
    exp_p.add_argument("destination", type=Path)
    exp_p.add_argument("--allow-ineligible", action="store_true")

    harbor_p = sub.add_parser("export-harbor", help="Export a frozen task directory in Harbor format.")
    harbor_p.add_argument("task_dir", type=Path)
    harbor_p.add_argument("destination", type=Path)

    strip_p = sub.add_parser(
        "strip-feature",
        help="Synthesize a hard task via Backward Feature Stripping from a local repo HEAD.",
    )
    strip_p.add_argument("--repo", required=True, help="owner/repo matching a RepoProfile")
    strip_p.add_argument("--checkout", type=Path, required=True, help="Local git checkout at HEAD")
    strip_p.add_argument("--task-id", required=True, help="Slug task id (e.g. click-strip-shell)")
    strip_p.add_argument("--f2p", action="append", required=True, help="Target F2P test file/node (repeatable)")
    strip_p.add_argument("--p2p", action="append", default=None, help="Optional P2P test paths/nodes (default: all other tests)")
    strip_p.add_argument("--out", type=Path, required=True, help="Output task package directory")
    strip_p.add_argument("--profiles", type=Path, default=None)
    strip_p.add_argument("--min-units", type=int, default=1)
    strip_p.add_argument("--max-units", type=int, default=80)
    strip_p.add_argument("--min-files", type=int, default=1)
    strip_p.add_argument("--max-files", type=int, default=15)
    strip_p.add_argument("--min-lines", type=int, default=8)
    strip_p.add_argument(
        "--strip-glob",
        action="append",
        default=[],
        help="Optional POSIX glob(s) restricting which source files may be stripped (repeatable)",
    )
    strip_p.add_argument(
        "--whitebox-policy",
        choices=("flag", "exclude", "preserve_stub"),
        default="flag",
    )
    strip_p.add_argument(
        "--recent-days",
        type=int,
        default=None,
        help="Anti-contamination recency window: only strip files changed within N days (e.g. 90)",
    )
    strip_p.add_argument(
        "--no-strip-docs",
        action="store_true",
        help="Keep docs/ and CHANGELOG files inside base.tar.gz",
    )
    strip_p.add_argument(
        "--allow-residual-warnings",
        action="store_true",
        help="Downgrade residual clue check from hard gate to advisory warnings",
    )
    strip_p.add_argument(
        "--verify",
        action="store_true",
        help="Immediately run zero-token dual-track pre-calibration on the synthesized package",
    )

    recent_p = sub.add_parser(
        "strip-recent",
        help="Bridge watch SQLite queue -> stripper: strip only recently merged features (1-3 months).",
    )
    recent_p.add_argument("--repo", required=True, help="owner/repo matching a RepoProfile")
    recent_p.add_argument("--state", type=Path, default=Path(".stoiceval/state"))
    recent_p.add_argument("--checkout", type=Path, required=True, help="Local git checkout with recent history")
    recent_p.add_argument("--out", type=Path, required=True, help="Output root for stripped task packages")
    recent_p.add_argument("--profiles", type=Path, default=None)
    recent_p.add_argument("--days", type=int, default=90, help="Lookback window in days (default: 90)")
    recent_p.add_argument("--max-targets", type=int, default=3)
    recent_p.add_argument("--min-files", type=int, default=1)
    recent_p.add_argument("--min-lines", type=int, default=30)
    recent_p.add_argument(
        "--strip-glob",
        action="append",
        default=[],
        help="Optional POSIX glob(s) restricting which source files may be stripped (repeatable)",
    )
    recent_p.add_argument(
        "--whitebox-policy",
        choices=("flag", "exclude", "preserve_stub"),
        default="flag",
    )
    recent_p.add_argument("--verify", action="store_true")

    rmine_p = sub.add_parser("review-mine", help="Mine 4-class PR review candidates.")
    rmine_p.add_argument(
        "--repo",
        action="append",
        default=[],
        help="owner/repo (repeatable; defaults to pytest, ruff, sglang)",
    )
    rmine_p.add_argument("--days", type=int, default=120)
    rmine_p.add_argument("--max-prs", type=int, default=250)
    rmine_p.add_argument("--per-repo", type=int, default=10)
    rmine_p.add_argument("--seed", type=int, default=42)
    rmine_p.add_argument(
        "--no-hardware-filter",
        action="store_true",
        help="Skip the SGLang RTX 4090 eligibility filter (calibration re-mining only)",
    )
    rmine_p.add_argument(
        "--pr-number",
        action="append",
        default=[],
        help="Re-mine a specific PR: `N` (single --repo) or `owner/repo#N` (repeatable; skips balancing)",
    )
    rmine_p.add_argument(
        "--technical-only",
        action="store_true",
        help="Keep only defect-backed technical rejections/request_changes and boost reverted PR ratio",
    )
    rmine_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-candidates.json"))

    rpack_p = sub.add_parser("review-pack", help="Build history-carved blind review packages.")
    rpack_p.add_argument("--candidates", type=Path, required=True, help="JSON from review-mine")
    rpack_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-packages"))
    rpack_p.add_argument("--repos-cache", type=Path, default=Path(".stoiceval/repos"))
    rpack_p.add_argument(
        "--with-after-fix",
        action="store_true",
        help="Project anchor-local repairs onto the same base and include the controls in this manifest",
    )

    calibrate = sub.add_parser("review-calibrate", help="Execute trusted curator witnesses on base/PR/fixed")
    calibrate.add_argument("--packages", type=Path, required=True)
    calibrate.add_argument("--witnesses", type=Path, required=True, help="Trusted test patches and commands")
    calibrate.add_argument("--timeout", type=int, default=180)
    calibrate.add_argument("--out", type=Path, required=True)
    library = sub.add_parser("behavior-index", help="Validate and unify Feature, Defect and Fix evidence")
    library.add_argument("--input", type=Path, action="append", required=True)
    library.add_argument("--out", type=Path, required=True)
    miner = sub.add_parser("repository-memory-mine", help="Mine offline historical decision candidates")
    miner.add_argument("--checkout", type=Path, required=True)
    miner.add_argument("--task-dir", type=Path, action="append", required=True)
    miner.add_argument("--discussions", type=Path, help="Optional archived GitHub issue comments")
    miner.add_argument("--out", type=Path, required=True)
    onboard = sub.add_parser("repository-memory-freeze", help="Verify historical Git quotations for one cohort")
    onboard.add_argument("--checkout", type=Path, required=True)
    onboard.add_argument("--evidence", type=Path, required=True)
    onboard.add_argument("--task-dir", type=Path, action="append", required=True)
    onboard.add_argument("--out", type=Path, required=True)

    pilot = sub.add_parser("maintainer-plan", help="Pre-register up to 30 verified maintainer tasks, offline")
    pilot.add_argument("--task-dir", type=Path, action="append", required=True)
    pilot.add_argument("--model", action="append", required=True)
    pilot.add_argument("--since", required=True, help="Exclusive UTC time cutoff")
    pilot.add_argument("--repeats", type=int, default=2)
    pilot.add_argument("--limit", type=int, default=30)
    pilot.add_argument("--out", type=Path, required=True)
    layout = sub.add_parser("maintainer-layout-audit", help="Check fixed PR position rules on archived packages, offline")
    layout.add_argument("--task-dir", type=Path, action="append", required=True)
    layout.add_argument("--out", type=Path, required=True)
    records = sub.add_parser("sandbox-audit", help="Verify saved maintainer submissions and grade histories offline")
    records.add_argument("--run-meta", type=Path, nargs="+", action="extend", required=True)
    records.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("maintainer-report", help="Audit matched maintainer pilot run_meta files")
    audit.add_argument("--plan", type=Path, required=True)
    audit.add_argument("--run-meta", type=Path, action="append", required=True)
    audit.add_argument("--regrade", type=Path, action="append", default=[], help="Complete sealed corrected task receipt")
    audit.add_argument("--review-out", type=Path, help="Write a separate model-blind review packet")
    audit.add_argument("--review", type=Path, action="append", default=[], help="Independent review receipt")
    audit.add_argument("--replay", type=Path, action="append", default=[], help="Curator regression replay receipt")
    audit.add_argument("--out", type=Path, required=True)
    draft = sub.add_parser("maintainer-draft", help="Extract private acceptance templates from a built task")
    draft.add_argument("--image", required=True, help="Immutable local Docker image ID")
    standards = sub.add_parser("maintainer-standards", help="Bind causal checks to a private task")
    standards.add_argument("--acceptance", type=Path, action="append", required=True)
    scoring = sub.add_parser("maintainer-score", help="Compare a trusted grade with reviewed claims")
    scoring.add_argument("--grade", type=Path, required=True)
    scoring.add_argument("--standards", type=Path, required=True)
    scoring.add_argument("--ballots", type=Path)
    for command in (draft, standards, scoring):
        command.add_argument("--task-dir", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    causal = sub.add_parser("maintainer-calibrate", help="Freeze a private causal defect check in Docker")
    for arg in ("task-dir", "spec", "curator-probe", "out"):
        causal.add_argument("--" + arg, type=Path, required=True)
    replay = sub.add_parser("maintainer-replay", help="Replay a curator test against a frozen rejection")
    mode = replay.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--archived", action="store_true", help="Diagnostic only, bound to the archived Clean-15 run")
    for arg in ("task-dir", "run-meta", "spec", "curator-test", "out"):
        replay.add_argument("--" + arg, type=Path, required=True)
    replay.add_argument("--pr", required=True)
    replay.add_argument("--finding-index", type=int, help="Zero-based index if the rejected PR has multiple findings")
    replay.add_argument("--control", type=Path, help="Optional curator source patch on top of the proposed PR")
    replay.add_argument("--repeats", type=int, choices=range(2, 6), default=2)
    triage = sub.add_parser("maintainer-triage-challenges", help="Build a model-blind challenge queue from maintainer runs")
    triage.add_argument("--tasks-root", type=Path, required=True)
    triage.add_argument("--run-meta", type=Path, action="append", required=True)
    triage.add_argument("--out", type=Path, required=True)
    triage.add_argument("--md-out", type=Path, default=None)
    triage.add_argument("--work-dir", type=Path, default=None)
    triage.add_argument("--ledger-dir", type=Path, help="Private append-only issue directory")
    triage.add_argument("--plan", type=Path, help="Frozen plan for pilot replay")
    triage.add_argument("--redact", action="append", help="Additional reviewer alias")
    triage.add_argument("--synthesize-witness", action="store_true", help="Opt-in automated witness synthesis for queued challenges")
    freeze = sub.add_parser("review-freeze", help="Create a new digest-bound release; list all excluded rows")
    for arg in ("packages", "supervision", "probe", "out"):
        freeze.add_argument("--" + arg, type=Path, required=True)
    freeze.add_argument("--evidence", type=Path)
    freeze.add_argument("--since", required=True, help="Exclusive live cutoff, ISO timestamp with zone")

    v6 = sub.add_parser("review-v6", help="Offline per-finding review and paired v5 diagnostics")
    v6.add_argument("--packages", type=Path, required=True)
    v6.add_argument("--report", type=Path, action="append", required=True)
    v6.add_argument("--targets", type=Path, help="Curated defect map for legacy snapshots")
    v6.add_argument("--ballots", type=Path, help="Evaluator-only judgments keyed by case ID")
    v6.add_argument("--out", type=Path, required=True, help="New output directory")

    rgrade_p = sub.add_parser("review-grade", help="Grade a structured PR review verdict JSON.")
    rgrade_p.add_argument("--package", type=Path, required=True, help="Packaged task directory")
    rgrade_p.add_argument("--verdict", type=Path, required=True, help="Verdict JSON file")
    rgrade_p.add_argument("--verify-poc", action="store_true", help="Run executable PoC verification")
    rgrade_p.add_argument(
        "--scoring-version",
        choices=("v2", "v3", "v4", "v5"),
        default="v5",
        help="v5: fixed-control evidence; v2-v4: historical scoring",
    )

    reval_p = sub.add_parser("review-eval", help="Run blind PR review eval on packaged tasks.")
    reval_p.add_argument("--exploratory", action="store_true", help="Allow unfrozen pilots only")
    reval_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    reval_p.add_argument("--model", required=True, help="Model ID on the configured relay")
    reval_p.add_argument("--api-base", default=None, help="Override STOICEVAL_API_BASE")
    reval_p.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    reval_p.add_argument(
        "--mode",
        choices=("codex", "multi-agent"),
        default="codex",
        help="Reviewer execution mode: single codex CLI or blind multi-agent Finder+Voter panel",
    )
    reval_p.add_argument(
        "--review-depth",
        choices=("auto", "quick", "standard", "deep"),
        default="auto",
        help="Risk-tiered depth for --mode multi-agent",
    )
    reval_p.add_argument("--profiles", type=Path, default=None, help="Optional repo profiles JSON")
    reval_p.add_argument(
        "--finder-model",
        action="append",
        default=[],
        help="Optional Finder model override(s) for --mode multi-agent (repeatable)",
    )
    reval_p.add_argument(
        "--voter-model",
        action="append",
        default=[],
        help="Optional Voter model override(s) for --mode multi-agent (repeatable)",
    )
    reval_p.add_argument("--voter-count", type=int, default=2)
    reval_p.add_argument("--lang", default="en", choices=("en", "zh"))
    reval_p.add_argument("--task-id", action="append", default=[], help="Optional task_id filter")
    reval_p.add_argument("--no-poc", action="store_true", help="Skip PoC sandbox verification")
    reval_p.add_argument("--timeout", type=int, default=360)
    reval_p.add_argument("--workers", type=int, default=1)
    reval_p.add_argument("--resume", action="store_true", help="Resume from existing --out file")
    reval_p.add_argument("--approved-from", type=Path, default=None, help="Supervision JSON filter")
    reval_p.add_argument("--repository-memory", type=Path, help="Frozen exploratory onboarding snapshot")
    reval_p.add_argument("--memory-dir", type=Path, default=None, help="Optional PitfallMemoryStore dir")
    reval_p.add_argument("--trace-dir", type=Path, default=None, help="Optional protocol JSONL/Mermaid dir")
    reval_p.add_argument(
        "--hitl",
        choices=("off", "cli", "checkpoint"),
        default="off",
        help="Human-in-the-loop escalation mode for --mode multi-agent",
    )
    reval_p.add_argument(
        "--hitl-signoff",
        action="store_true",
        help="Require human sign-off before emitting a blocking verdict",
    )
    reval_p.add_argument(
        "--hitl-checkpoint-dir",
        type=Path,
        default=Path(".stoiceval/hitl-checkpoints"),
        help="Checkpoint directory used when --hitl checkpoint is active",
    )
    reval_p.add_argument(
        "--token-efficient",
        action="store_true",
        help="Enable security-lens gating and hunk/finding-scoped slicing to cut token usage",
    )
    reval_p.add_argument(
        "--scoring-version",
        choices=("v2", "v3", "v4", "v5"),
        default="v5",
        help="v5: fixed-control evidence; v2-v4: historical scoring",
    )
    reval_p.add_argument(
        "--require-pairs",
        action="store_true",
        help="Require before/after-fix pairs in manifest.json and report pair flip-rate & gated score",
    )
    reval_p.add_argument("--out", type=Path, default=None)

    rsup_p = sub.add_parser("review-supervise", help="Run StoicEval Reviewer Gate on review packages.")
    rsup_p.add_argument("--skeptic-model", help="Independent, label-blind contract challenge")
    rsup_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rsup_p.add_argument("--model", default=None, help="Reviewer model ID (defaults to STOICEVAL_REVIEW_MODEL/STOICEVAL_MODEL)")
    rsup_p.add_argument("--api-base", default=None)
    rsup_p.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    rsup_p.add_argument("--lang", default="en", choices=("en", "zh"))
    rsup_p.add_argument("--memory-dir", type=Path, default=Path(".stoiceval/review-memory/curation"))
    rsup_p.add_argument("--workers", type=int, default=3)
    rsup_p.add_argument("--task-id", action="append", default=[])
    rsup_p.add_argument(
        "--apply-revisions",
        action="store_true",
        help="Write sanitized revised_instruction to blind/PR_CONTEXT.md and require another supervision pass",
    )
    rsup_p.add_argument(
        "--multi-agent",
        action="store_true",
        help="Enable risk-tiered multi-agent Finder+Voter curation panel",
    )
    rsup_p.add_argument(
        "--review-depth",
        choices=("auto", "quick", "standard", "deep"),
        default="auto",
        help="Risk-tiered depth for --multi-agent curation",
    )
    rsup_p.add_argument("--profiles", type=Path, default=None, help="Optional repo profiles JSON")
    rsup_p.add_argument("--finder-model", action="append", default=[])
    rsup_p.add_argument("--voter-model", action="append", default=[])
    rsup_p.add_argument("--voter-count", type=int, default=2)
    rsup_p.add_argument(
        "--label-effort",
        default="medium",
        choices=("low", "medium", "high"),
        help="Reasoning effort of the anchor/label adjudication gate for request_changes/reject tasks",
    )
    rsup_p.add_argument("--timeout", type=int, default=180)
    rsup_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-supervision.json"))

    rarb_p = sub.add_parser("review-arbitrate", help="Arbitrate multi-model review disagreements.")
    rarb_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rarb_p.add_argument("--report", type=Path, action="append", required=True, help="review-eval report JSON")
    rarb_p.add_argument("--model", default=None, help="Arbitrator model ID (defaults to STOICEVAL_REVIEW_MODEL/STOICEVAL_MODEL)")
    rarb_p.add_argument("--api-base", default=None)
    rarb_p.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    rarb_p.add_argument("--lang", default="en", choices=("en", "zh"))
    rarb_p.add_argument("--memory-dir", type=Path, default=Path(".stoiceval/review-memory/curation"))
    rarb_p.add_argument("--workers", type=int, default=2)
    rarb_p.add_argument("--timeout", type=int, default=180)
    rarb_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-arbitration.json"))

    rprobe_p = sub.add_parser(
        "review-probe",
        help="Pre-freeze bug-hunt: quarantine approved merge_ready tasks that hide a PoC-verified defect.",
    )
    rprobe_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rprobe_p.add_argument("--model", required=True, help="Model ID on the configured relay")
    rprobe_p.add_argument("--api-base", default=None)
    rprobe_p.add_argument("--approved-from", type=Path, default=None, help="Supervision JSON filter")
    rprobe_p.add_argument("--labels", action="append", default=[], help="Labels to probe (default merge_ready)")
    rprobe_p.add_argument("--effort", default="high", choices=("low", "medium", "high"))
    rprobe_p.add_argument("--workers", type=int, default=2)
    rprobe_p.add_argument("--timeout", type=int, default=600)
    rprobe_p.add_argument("--memory-dir", type=Path, default=None)
    rprobe_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-probe.json"))

    rsmoke_p = sub.add_parser(
        "review-smoke",
        help="CPU env smoke test: run PR-touched test files on base+pr.patch and write env_smoke.json.",
    )
    rsmoke_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rsmoke_p.add_argument("--task-id", action="append", default=[])
    rsmoke_p.add_argument("--timeout", type=int, default=300)
    rsmoke_p.add_argument("--out", type=Path, default=None)

    rrev_p = sub.add_parser(
        "review-reverify",
        help="Re-verify saved PoCs offline (zero LLM tokens) and recompute dual metrics.",
    )
    rrev_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rrev_p.add_argument("--report", type=Path, required=True, help="Saved review-eval report JSON")
    rrev_p.add_argument("--task-id", action="append", default=[], help="Optional task_id filter")
    rrev_p.add_argument(
        "--include-gpu",
        action="store_true",
        help="Also re-run gpu-4090 tasks remotely via WSL2GpuRunner",
    )
    rrev_p.add_argument("--timeout", type=int, default=180)
    rrev_p.add_argument(
        "--scoring-version",
        choices=("v2", "v3", "v4", "v5"),
        default="v5",
        help="v5: fixed-control evidence; v2-v4: historical scoring",
    )
    rrev_p.add_argument("--out", type=Path, default=None)

    rpair_p = sub.add_parser(
        "review-pack-pairs",
        help="Package final_head_sha after-fix merge_ready counterparts for request_changes tasks.",
    )
    rpair_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rpair_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-packages-after-fix"))
    rpair_p.add_argument("--repos-cache", type=Path, default=Path(".stoiceval/repos"))
    rpair_p.add_argument("--task-id", action="append", default=[], help="Optional task_id filter")

    rres_p = sub.add_parser(
        "review-resume",
        help="Save a human HITL decision for a paused checkpoint.",
    )
    rres_p.add_argument("--checkpoint", type=Path, required=True, help="Paused checkpoint JSON path")
    rres_p.add_argument("--action", required=True, help="Chosen HITL action")
    rres_p.add_argument("--note", default="", help="Optional maintainer guidance note")
    rres_p.add_argument("--finding-id", action="append", default=[], help="Optional target finding ID")

    rtr_p = sub.add_parser(
        "review-trace",
        help="Summarize a protocol messages.jsonl trace and export a Mermaid sequence diagram.",
    )
    rtr_p.add_argument("--trace", type=Path, required=True, help="Path to *.messages.jsonl")
    rtr_p.add_argument("--mermaid-out", type=Path, default=None, help="Optional Markdown file output")

    rcmp_p = sub.add_parser(
        "review-compare",
        help="Compare Single-Agent vs Multi-Agent review reports (offline or live matched run).",
    )
    rcmp_p.add_argument("--baseline", type=Path, default=None, help="Existing single-agent report JSON")
    rcmp_p.add_argument("--multi-agent", type=Path, default=None, help="Existing multi-agent report JSON")
    rcmp_p.add_argument(
        "--baseline-repeat",
        type=Path,
        action="append",
        default=[],
        help="Additional replicate JSON reports for baseline (enables 2-level bootstrap)",
    )
    rcmp_p.add_argument(
        "--multi-agent-repeat",
        type=Path,
        action="append",
        default=[],
        help="Additional replicate JSON reports for multi-agent (enables 2-level bootstrap)",
    )
    rcmp_p.add_argument("--expected-delta", type=float, default=None, help="Expected score gain (%) for noise gate")
    rcmp_p.add_argument("--pricing", type=Path, default=None, help="Optional JSON pricing table (USD/1M tokens)")
    rcmp_p.add_argument("--cost-input-per-m", type=float, default=None, help="Override input USD/1M tokens")
    rcmp_p.add_argument("--cost-output-per-m", type=float, default=None, help="Override output USD/1M tokens")
    rcmp_p.add_argument("--arbitration", type=Path, default=None, help="Optional arbitration JSON for Clean split")
    rcmp_p.add_argument("--mermaid-trace", type=Path, default=None, help="Optional messages.jsonl for Mermaid")
    rcmp_p.add_argument("--out", type=Path, default=None, help="Optional Markdown report output path")
    rcmp_p.add_argument("--json-out", type=Path, default=None, help="Optional JSON comparison output path")
    rcmp_p.add_argument("--run-both", action="store_true", help="Run matched single vs multi eval live")
    rcmp_p.add_argument("--exploratory", action="store_true")
    rcmp_p.add_argument("--scoring-version", choices=("v2", "v3", "v4", "v5"), default="v5")
    rcmp_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rcmp_p.add_argument("--model", default=None, help="Model ID for --run-both")
    rcmp_p.add_argument("--api-base", default=None)
    rcmp_p.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    rcmp_p.add_argument("--multi-depth", default="deep", choices=("auto", "quick", "standard", "deep"))
    rcmp_p.add_argument("--voter-count", type=int, default=2)
    rcmp_p.add_argument("--profiles", type=Path, default=None)
    rcmp_p.add_argument("--approved-from", type=Path, default=None)
    rcmp_p.add_argument("--repository-memory", type=Path, help="Frozen exploratory onboarding snapshot")
    rcmp_p.add_argument("--memory-dir", type=Path, default=None)
    rcmp_p.add_argument("--task-id", action="append", default=[])
    rcmp_p.add_argument("--no-poc", action="store_true")
    rcmp_p.add_argument("--workers", type=int, default=1)
    rcmp_p.add_argument("--max-panel-workers", type=int, default=2)
    rcmp_p.add_argument(
        "--token-efficient",
        action="store_true",
        help="Enable security-lens gating and hunk/finding-scoped slicing on the multi-agent run",
    )
    rcmp_p.add_argument("--lang", default="en", choices=("en", "zh"))
    rcmp_p.add_argument("--out-dir", type=Path, default=Path(".stoiceval/compare"))

    rnoise_p = sub.add_parser(
        "review-noise-floor",
        help="Measure run-to-run noise floor, flip rate, and MDE across replicate runs.",
    )
    rnoise_p.add_argument("--report", type=Path, action="append", default=[], help="Saved review-eval report JSON (repeatable, >=2)")
    rnoise_p.add_argument("--expected-delta", type=float, default=None, help="Expected gain (%) to gate against MDE")
    rnoise_p.add_argument("--out", type=Path, default=None, help="Optional Markdown output path")
    rnoise_p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    rnoise_p.add_argument("--run-repeats", type=int, default=0, help="Run N live replicates instead of offline reports")
    rnoise_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rnoise_p.add_argument("--model", default=None)
    rnoise_p.add_argument("--api-base", default=None)
    rnoise_p.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    rnoise_p.add_argument("--review-depth", default="auto", choices=("auto", "quick", "standard", "deep"))
    rnoise_p.add_argument("--voter-count", type=int, default=2)
    rnoise_p.add_argument("--profiles", type=Path, default=None)
    rnoise_p.add_argument("--task-id", action="append", default=[])
    rnoise_p.add_argument("--approved-from", type=Path, default=None)
    rnoise_p.add_argument("--memory-dir", type=Path, default=None)
    rnoise_p.add_argument("--no-poc", action="store_true")
    rnoise_p.add_argument("--token-efficient", action="store_true")
    rnoise_p.add_argument("--scoring-version", choices=("v2", "v3", "v4", "v5"), default="v5")
    rnoise_p.add_argument("--workers", type=int, default=1)
    rnoise_p.add_argument("--resume", action="store_true")
    rnoise_p.add_argument("--lang", default="en", choices=("en", "zh"))
    rnoise_p.add_argument("--out-dir", type=Path, default=Path(".stoiceval/noise-floor"))

    rdiag_p = sub.add_parser(
        "review-diagnose",
        help="Run automated baseline diagnostics (floor/ceiling, ties, all-fail, effort scaling).",
    )
    rdiag_p.add_argument("--report", type=Path, action="append", default=[], help="Saved review-eval report JSON (repeatable)")
    rdiag_p.add_argument("--label", action="append", default=[], help="Optional label for each --report")
    rdiag_p.add_argument("--saturation", type=float, default=95.0, help="Ceiling saturation threshold (%)")
    rdiag_p.add_argument("--max-tie-rate", type=float, default=0.75, help="High tie-rate warning threshold (0-1)")
    rdiag_p.add_argument("--out", type=Path, default=None, help="Optional Markdown output path")
    rdiag_p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    rdiag_p.add_argument("--run-effort-ladder", action="store_true", help="Run live low/medium/high effort ladder")
    rdiag_p.add_argument("--efforts", default="low,medium,high", help="Comma-separated efforts for ladder")
    rdiag_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rdiag_p.add_argument("--model", default=None)
    rdiag_p.add_argument("--api-base", default=None)
    rdiag_p.add_argument("--review-depth", default="auto", choices=("auto", "quick", "standard", "deep"))
    rdiag_p.add_argument("--voter-count", type=int, default=2)
    rdiag_p.add_argument("--profiles", type=Path, default=None)
    rdiag_p.add_argument("--task-id", action="append", default=[])
    rdiag_p.add_argument("--approved-from", type=Path, default=None)
    rdiag_p.add_argument("--no-poc", action="store_true")
    rdiag_p.add_argument("--token-efficient", action="store_true")
    rdiag_p.add_argument("--scoring-version", choices=("v2", "v3", "v4", "v5"), default="v5")
    rdiag_p.add_argument("--workers", type=int, default=1)
    rdiag_p.add_argument("--lang", default="en", choices=("en", "zh"))
    rdiag_p.add_argument("--out-dir", type=Path, default=Path(".stoiceval/diagnostics"))

    rmem_p = sub.add_parser(
        "review-memory-gate",
        help="Temporal Train/Test split, Gate-3 hygiene audit, and PitfallMemory promotion/rollback.",
    )
    rmem_p.add_argument("--split-only", action="store_true", help="Only compute chronological Train/Test split")
    rmem_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rmem_p.add_argument("--train-ratio", type=float, default=0.7)
    rmem_p.add_argument("--cutoff-ts", default=None, help="Optional explicit ISO timestamp cutoff")
    rmem_p.add_argument("--stratify-by-repo", action="store_true")
    rmem_p.add_argument("--approved-from", type=Path, default=None)
    rmem_p.add_argument("--audit-hygiene", action="store_true", help="Audit PitfallMemoryStore for Gate-3 leakage")
    rmem_p.add_argument("--quarantine", action="store_true", help="Quarantine violating facts during --audit-hygiene")
    rmem_p.add_argument("--memory-dir", type=Path, default=Path(".stoiceval/review-memory"))
    rmem_p.add_argument("--baseline-train", type=Path, default=None)
    rmem_p.add_argument("--candidate-train", type=Path, default=None)
    rmem_p.add_argument("--baseline-test", type=Path, default=None)
    rmem_p.add_argument("--candidate-test", type=Path, default=None)
    rmem_p.add_argument("--fact-id", action="append", default=[], help="Candidate fact IDs (default: all candidate facts)")
    rmem_p.add_argument("--tolerance", type=float, default=0.01)
    rmem_p.add_argument("--allow-non-regression", action="store_true")
    rmem_p.add_argument("--noise-mde", type=float, default=None)
    rmem_p.add_argument("--strict-noise-gate", action="store_true")
    rmem_p.add_argument("--dry-run", action="store_true")
    rmem_p.add_argument("--ledger", type=Path, default=None)
    rmem_p.add_argument("--out", type=Path, default=None)
    rmem_p.add_argument("--json-out", type=Path, default=None)

    rcost_p = sub.add_parser(
        "review-hillclimb-cost",
        help="Offline USD/Pareto analysis or greedy single-axis cost hillclimbing.",
    )
    rcost_p.add_argument("--report", action="append", default=[], help="Report path or label=path.json (repeatable)")
    rcost_p.add_argument("--split", type=Path, default=None, help="Optional temporal split JSON")
    rcost_p.add_argument("--pricing", type=Path, default=None, help="Optional JSON pricing table (USD/1M tokens)")
    rcost_p.add_argument("--cost-input-per-m", type=float, default=None)
    rcost_p.add_argument("--cost-output-per-m", type=float, default=None)
    rcost_p.add_argument("--out", type=Path, default=None, help="Optional Markdown output path")
    rcost_p.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    rcost_p.add_argument("--run-live", action="store_true", help="Run live greedy single-axis cost hillclimbing")
    rcost_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rcost_p.add_argument("--model", default=None)
    rcost_p.add_argument("--model-ladder", default="", help="Comma-separated model fallback order")
    rcost_p.add_argument("--api-base", default=None)
    rcost_p.add_argument("--effort", default="high", choices=("low", "medium", "high"))
    rcost_p.add_argument("--review-depth", default="deep", choices=("auto", "quick", "standard", "deep"))
    rcost_p.add_argument("--voter-count", type=int, default=2)
    rcost_p.add_argument("--token-efficient", action="store_true")
    rcost_p.add_argument("--train-ratio", type=float, default=0.7)
    rcost_p.add_argument("--max-steps", type=int, default=8)
    rcost_p.add_argument("--stagnation-limit", type=int, default=3)
    rcost_p.add_argument("--max-score-drop", type=float, default=0.0)
    rcost_p.add_argument("--max-fp-increase", type=float, default=5.0)
    rcost_p.add_argument("--profiles", type=Path, default=None)
    rcost_p.add_argument("--approved-from", type=Path, default=None)
    rcost_p.add_argument("--no-poc", action="store_true")
    rcost_p.add_argument("--workers", type=int, default=1)
    rcost_p.add_argument("--scoring-version", choices=("v2", "v3", "v4", "v5"), default="v5")
    rcost_p.add_argument("--lang", default="en", choices=("en", "zh"))
    rcost_p.add_argument("--ledger", type=Path, default=None)
    rcost_p.add_argument("--out-dir", type=Path, default=Path(".stoiceval/cost-hillclimb"))

    dcol_p = sub.add_parser(
        "discovery-collect",
        help="Sidecar: collect PoC-verified latent bugs from saved review reports.",
    )
    dcol_p.add_argument("--report", type=Path, action="append", required=True, help="Saved review report JSON (repeatable)")
    dcol_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    dcol_p.add_argument("--out", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    dcol_p.add_argument("--include-all-verified-blocks", action="store_true")

    dcolm_p = sub.add_parser(
        "discovery-collect-maintainer",
        help="Sidecar: collect JUSTIFIED_NEW_BUG findings from live-pr-maintainer grade_v2.json files.",
    )
    dcolm_p.add_argument("--grade-json", type=Path, action="append", required=True)
    dcolm_p.add_argument("--task-dir", type=Path, action="append", required=True)
    dcolm_p.add_argument("--poc-map", type=Path, required=True)
    dcolm_p.add_argument("--out", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    dcolm_p.add_argument("--source-model", default="gpt-6.2-astra")

    dded_p = sub.add_parser(
        "discovery-dedup",
        help="Sidecar (front-end): check upstream issues for existing reports before verify/review/publish.",
    )
    dded_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    dded_p.add_argument("--discovery-id", action="append", default=[])

    dver_p = sub.add_parser(
        "discovery-verify-head",
        help="Sidecar (online): check whether collected discoveries still reproduce on upstream HEAD.",
    )
    dver_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    dver_p.add_argument("--discovery-id", action="append", default=[])
    dver_p.add_argument("--repos-cache", type=Path, default=Path(".stoiceval/upstream-repos"))
    dver_p.add_argument("--repo-checkout", action="append", default=[], help="Optional owner/repo=/local/path override")
    dver_p.add_argument("--remote-ssh-target", default=None, help="SSH host for GPU/Rust remote WSL2 verification")
    dver_p.add_argument("--remote-wsl-distro", default="Ubuntu-22.04")
    dver_p.add_argument("--remote-venv", default="/root/src/sglang/.venv")
    dver_p.add_argument("--timeout", type=int, default=180)

    drev_p = sub.add_parser(
        "discovery-review",
        help="Sidecar: run a fresh independent Reviewer Agent to re-audit and draft a GitHub issue.",
    )
    drev_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    drev_p.add_argument("--discovery-id", action="append", default=[])
    drev_p.add_argument(
        "--model",
        default=None,
        help="Override review model (defaults to gemini-4-hydrogen when --provider gemini; use gemini-4-neon for complex cases).",
    )
    drev_p.add_argument("--api-base", default=None)
    drev_p.add_argument("--provider", default="auto", choices=("auto", "openai", "gemini"))
    drev_p.add_argument("--effort", default="high", choices=("low", "medium", "high"))
    drev_p.add_argument("--no-duplicate-check", action="store_true")
    drev_p.add_argument("--include-already-fixed", action="store_true")
    drev_p.add_argument("--timeout", type=int, default=240)
    drev_p.add_argument("--lang", default="en", choices=("en", "zh"))

    dpub_p = sub.add_parser(
        "discovery-publish",
        help="Sidecar: preview (default dry-run) or publish an approved discovery via gh CLI.",
    )
    dpub_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    dpub_p.add_argument("--discovery-id", required=True)
    dpub_p.add_argument("--target-repo", default=None, help="Optional owner/repo override")
    dpub_p.add_argument("--label", action="append", default=[])
    dpub_p.add_argument("--allow-needs-human", action="store_true")
    dpub_p.add_argument("--skip-duplicate-check", action="store_true")
    dpub_p.add_argument("--confirm-publish", action="store_true", help="Actually execute gh issue create (otherwise dry-run)")

    dstat_p = sub.add_parser(
        "discovery-status",
        help="Sidecar: inspect discovery store status and records.",
    )
    dstat_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))

    djules_p = sub.add_parser(
        "discovery-send-jules",
        help="Sidecar: dispatch an approved discovery to Google Jules CLI (dry-run by default).",
    )
    djules_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    djules_p.add_argument("--discovery-id", required=True)
    djules_p.add_argument("--fork-owner", default="chilltongx")
    djules_p.add_argument("--target-repo", default=None)
    djules_p.add_argument("--allow-needs-human", action="store_true")
    djules_p.add_argument("--confirm-send", action="store_true")

    djpull_p = sub.add_parser(
        "discovery-pull-jules",
        help="Sidecar: pull a completed Jules session patch into the discovery record.",
    )
    djpull_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    djpull_p.add_argument("--discovery-id", required=True)
    djpull_p.add_argument("--session-id", default=None)

    dexp_p = sub.add_parser(
        "discovery-experience",
        help="Sidecar: backfill or summarize local upstream discovery experience ledger.",
    )
    dexp_p.add_argument("--store", type=Path, default=Path(".stoiceval/upstream-discoveries"))
    dexp_p.add_argument("--rebuild", action="store_true")

    akb_p = sub.add_parser(
        "authoring-kb-dream",
        help="Mine authoring badcases via TraceDance anchors and run Anthropic Dream 3-tier consolidation.",
    )
    akb_p.add_argument("--input", type=Path, action="append", default=[], help="Receipt file or directory (repeatable)")
    akb_p.add_argument("--kb-dir", type=Path, default=Path(".stoiceval/authoring-dream-kb"))
    akb_p.add_argument("--no-promote", action="store_true", help="Stage Dream snapshot without promoting to active")
    akb_p.add_argument("--promote-version", default=None, help="Promote an existing staged version ID to active")
    akb_p.add_argument("--rollback-version", default=None, help="Roll back active KB to a prior staged version ID")
    akb_p.add_argument("--retrieve", action="store_true", help="Preview 3-tier leakage-guarded retrieval without modifying KB")
    akb_p.add_argument("--repo", default="tobymao/sqlglot")
    akb_p.add_argument("--runner", default="")
    akb_p.add_argument("--mode", default="probe_type_a")
    akb_p.add_argument("--task-id", default="")
    akb_p.add_argument("--pr-number", default=None)
    akb_p.add_argument("--path", action="append", default=[])
    akb_p.add_argument("--query", default="")
    akb_p.add_argument("--cutoff-ts", default=None)
    akb_p.add_argument("--max-chars", type=int, default=2200)
    akb_p.add_argument("--out-json", type=Path, default=None)

    aab_p = sub.add_parser(
        "authoring-ab",
        help="Pre-register or evaluate paired/split A/B experiments for the 3-tier Authoring Dream KB.",
    )
    aab_p.add_argument("--kb-dir", type=Path, default=Path(".stoiceval/authoring-dream-kb"))
    aab_p.add_argument("--design", choices=("paired", "split"), default="paired")
    aab_p.add_argument("--seed", type=int, default=20261227)
    aab_p.add_argument("--cutoff-ts", default=None)
    aab_p.add_argument("--task-dir", type=Path, action="append", default=[], help="Assembled L3 task_dir (repeatable)")
    aab_p.add_argument("--candidates-jsonl", type=Path, action="append", default=[], help="Mined 21d candidate JSONL (repeatable)")
    aab_p.add_argument("--mode", action="append", default=[], help="Synthesis modes (default: a_feature, b_trap, probe_type_a)")
    aab_p.add_argument("--plan-only", action="store_true", help="Emit pre-registered ab_plan.json offline without model calls")
    aab_p.add_argument("--control-report", type=Path, action="append", default=[], help="Control trial JSON report(s)")
    aab_p.add_argument("--treatment-report", type=Path, action="append", default=[], help="With-Authoring-KB trial JSON report(s)")
    aab_p.add_argument("--skeptic-report", type=Path, default=None, help="Optional blind skeptic/review-v6 false-defect verdicts JSON")
    aab_p.add_argument("--record-feedback", action="store_true", help="Feed trial outcomes back into Dream KB utility counters")
    aab_p.add_argument("--out-dir", type=Path, required=True)

    return parser


def _parse_solvers(specs: list[str], image: str | None = None) -> list[SolverAdapter]:
    solvers: list[SolverAdapter] = []
    for raw in specs:
        if "=" not in raw:
            raise SystemExit(f"Invalid --solver '{raw}': expected 'name=command template'")
        name, cmd = raw.split("=", 1)
        solvers.append(CommandSolverAdapter(name.strip(), cmd.strip(), docker_image=image))
    return solvers


def _build_pipeline(args: argparse.Namespace) -> LiveEvalPipeline:
    config = EngineConfig.from_env(profiles_path=args.profiles)
    if getattr(args, "multi_agent_review", False) or getattr(args, "review_depth", None) is not None:
        config.enable_multi_agent_review = True
    if getattr(args, "review_depth", None) is not None:
        config.review_depth = str(args.review_depth)
    if getattr(args, "voter_count", None) is not None:
        config.review_voter_count = max(1, int(args.voter_count))
    llm = OpenAICompatibleProvider()
    solver_image = getattr(args, "solver_image", None)
    if args.docker or solver_image:
        images = {
            repo: prof.docker_image
            for repo, prof in config.repo_profiles.items()
            if prof.docker_image
        }
        verifier = DockerPytestVerifier(image_by_repo=images, default_image=solver_image or "python:3.12-slim")
    else:
        py_map = {
            repo: prof.python_executable
            for repo, prof in config.repo_profiles.items()
            if prof.python_executable
        }
        exe_map = {
            repo: prof.test_executable
            for repo, prof in config.repo_profiles.items()
            if prof.test_executable
        }
        verifier = LocalPytestVerifier(python_by_repo=py_map, executable_by_repo=exe_map)
    memory = PitfallMemoryStore(args.state / "pitfall-memory")
    cov_db = (
        Path(config.coverage_index_path)
        if config.coverage_index_path
        else args.state / "coverage-index.sqlite3"
    )
    cov_index = CoverageReverseIndex(cov_db) if cov_db.is_file() else None
    return LiveEvalPipeline(
        config=config,
        llm=llm,
        verifier=verifier,
        solvers=_parse_solvers(args.solver, solver_image),
        memory_store=memory,
        coverage_index=cov_index,
    )


def _coding_audit(args: argparse.Namespace) -> int:
    task, out = args.task_dir.resolve(), args.out.resolve()
    if out.is_relative_to(task):
        raise ValueError("Keep audit outputs outside the task package")
    out.mkdir(parents=True, exist_ok=False)
    verifier = (
        DockerPytestVerifier(image_by_repo={}, default_image=args.image)
        if args.image
        else LocalPytestVerifier(
            default_python=str(args.python.absolute()) if args.python else None
        )
    )
    pipeline = LiveEvalPipeline(
        config=EngineConfig(enable_redteam=False), llm=OpenAICompatibleProvider(), verifier=verifier
    )
    inputs = {"task_id": task.name, "source_digest": task_fingerprint(task), "patches": {}}
    with tempfile.TemporaryDirectory() as scratch:
        package = copy_task_tree(task, Path(scratch) / "source" / task.name)
        if args.extra_checks:
            meta = json.loads((package / "source.json").read_text(encoding="utf-8"))
            if meta.get("runner", "pytest") != "pytest":
                raise ValueError("--extra-checks requires a pytest package")
            extra = Path(scratch) / "checks" / task.name / "checks.py"
            extra.parent.mkdir(parents=True)
            extra.write_bytes(args.extra_checks.read_bytes())
            package = amend_checks(package, extra.parent.parent, Path(scratch) / "versions")
            inputs["extra_checks"] = str(args.extra_checks.resolve())
        for kind, paths in (("alternative", args.alternative), ("mutant", args.mutant)):
            for index, path in enumerate(paths, 1):
                name = f"{kind}-audit-{index}.patch"
                with (package / name).open("xb") as stream:
                    stream.write(path.read_bytes())
                inputs["patches"][name] = str(path.resolve())
        inputs["audited_digest"] = task_fingerprint(package)
        atomic_write_json(out / "inputs.json", inputs)
        try:
            evidence = pipeline.calibrate_task(package, out, audit_controls=True)
        except (CalibrationFailure, RuntimeError) as exc:
            path = out / "failed-calibration.json"
            if not path.exists():
                raise
            evidence = json.loads(path.read_text(encoding="utf-8"))
            status = "HOLD" if isinstance(exc, CalibrationFailure) else "INFRA_ERROR"
        else:
            status = "PASS"
    controls = evidence.get("control_summary") or {}
    coverage = (
        "BOTH"
        if controls.get("alternatives_measured") and controls.get("mutants_measured")
        else "PARTIAL"
        if controls.get("alternatives_measured") or controls.get("mutants_measured")
        else "NONE"
    )
    result = {
        "status": status,
        "out": str(out),
        "controls": controls,
        "coverage": coverage,
        "diagnostic_only": bool(evidence.get("diagnostic_only")),
        "stages": {
            stage: evidence[stage]["summary"]
            for stage in ("baseline", "baseline_p2p", "gold")
            if stage in evidence
        },
    }
    atomic_write_json(out / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return {"PASS": 0, "HOLD": 1, "INFRA_ERROR": 2}[status]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "coding-audit":
        return _coding_audit(args)
    if args.command == "repository-memory-mine":
        from stoiceval_live.memory.decisions import mine

        report = mine(args.checkout, args.task_dir, args.discussions)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in (("report", report), ("candidates", report["candidates"])):
            (args.out / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(report["counts"]))
        return 0
    if args.command == "repository-memory-freeze":
        from stoiceval_live.memory.repository import freeze

        data = freeze(args.checkout, args.evidence, args.task_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
        print(data["digest"])
        return 0
    if args.command == "review-compare" and args.repository_memory and not args.run_both:
        raise SystemExit("--repository-memory requires --run-both")
    if args.command == "scan":
        db = connect_queue(args.state)
        now = datetime.now(UTC).replace(microsecond=0)
        summary = {}
        try:
            for repo in args.repo:
                count = scan_repository(db, repo, now, bootstrap_days=args.bootstrap_days)
                summary[repo] = {"ingested": count}
        finally:
            db.close()
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "status":
        db = connect_queue(args.state)
        try:
            print(json.dumps(queue_status(db), indent=2, ensure_ascii=False))
        finally:
            db.close()
        return 0

    if args.command == "index-coverage":
        config = EngineConfig.from_env(profiles_path=args.profiles)
        norm_repo = args.repo.strip().lower()
        profile = config.repo_profiles.get(norm_repo)
        if profile is None:
            raise SystemExit(f"Unknown repository profile: {norm_repo}")
        commit_sha = subprocess.check_output(
            ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        cov_db = (
            Path(config.coverage_index_path)
            if config.coverage_index_path
            else args.state / "coverage-index.sqlite3"
        )
        index = CoverageReverseIndex(cov_db)
        info = index.build_from_pytest_coverage(
            norm_repo,
            commit_sha,
            args.checkout,
            test_prefix=profile.test_prefix,
            python_roots=profile.python_roots,
            pytest_args=profile.pytest_args,
            python_executable=profile.python_executable,
            timeout_sec=args.timeout,
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.command == "cycle":
        pipeline = _build_pipeline(args)
        report = pipeline.run_cycle(
            state_dir=args.state,
            out_dir=args.out,
            repos=args.repo,
            per_repo=args.per_repo,
            bootstrap_days=args.bootstrap_days,
            prepare_only=args.prepare_only,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.command == "follow":
        pipeline = _build_pipeline(args)
        pipeline.follow_forever(
            state_dir=args.state,
            out_dir=args.out,
            repos=args.repo,
            interval_sec=args.interval,
            per_repo=args.per_repo,
            bootstrap_days=args.bootstrap_days,
            prepare_only=args.prepare_only,
        )
        return 0

    if args.command == "export-blind":
        export_blind_release(
            args.index,
            args.task_id,
            args.destination,
            allow_ineligible=args.allow_ineligible,
        )
        print(f"Exported blind workspace to {args.destination}")
        return 0

    if args.command == "export-harbor":
        export_harbor_task(args.task_dir, args.destination)
        print(f"Exported Harbor task to {args.destination}")
        return 0

    if args.command == "strip-feature":
        config = EngineConfig.from_env(profiles_path=args.profiles)
        norm_repo = args.repo.strip().lower()
        profile = config.repo_profiles.get(norm_repo)
        if profile is None:
            raise SystemExit(f"Unknown repository profile: {norm_repo}")
        scfg = StripConfig(
            min_units=args.min_units,
            max_units=args.max_units,
            min_files=args.min_files,
            max_files=args.max_files,
            min_stripped_lines=args.min_lines,
            strip_globs=tuple(args.strip_glob or ()),
            whitebox_policy=args.whitebox_policy,
            recent_days=args.recent_days,
            strip_docs_and_changelogs=not args.no_strip_docs,
            strict_residual_gate=not args.allow_residual_warnings,
        )
        pkg_dir = build_stripped_task_package(
            args.checkout,
            args.out,
            task_id=args.task_id,
            profile=profile,
            f2p_selectors=args.f2p,
            p2p_selectors=args.p2p,
            strip_config=scfg,
            engine_config=config,
        )
        meta = json.loads((pkg_dir / "source.json").read_text(encoding="utf-8"))
        out_payload: dict[str, object] = {
            "task_dir": str(pkg_dir),
            "stripped_summary": meta.get("stripped_summary"),
            "whitebox_couplings": meta.get("whitebox_couplings"),
            "f2p_count": len(meta.get("f2p_checks") or []),
            "p2p_count": len(meta.get("p2p_checks") or []),
        }
        if args.verify:
            verifier = LocalPytestVerifier(
                python_by_repo={norm_repo: profile.python_executable}
                if profile.python_executable
                else {}
            )
            pipe = LiveEvalPipeline(
                config=config,
                llm=OpenAICompatibleProvider(api_key="unused"),
                verifier=verifier,
            )
            skey = task_fingerprint(pkg_dir, verifier_salt=verifier.identity)
            ev = pipe.pre_calibrate(pkg_dir, pkg_dir.parent / ".verify-cache", skey)
            out_payload["pre_calibration"] = {
                "baseline": ev["baseline"]["verdict"],
                "gold": ev["gold"]["verdict"],
                "p2p_pruning": ev.get("p2p_pruning"),
            }
        print(json.dumps(out_payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "strip-recent":
        config = EngineConfig.from_env(profiles_path=args.profiles)
        norm_repo = args.repo.strip().lower()
        profile = config.repo_profiles.get(norm_repo)
        if profile is None:
            raise SystemExit(f"Unknown repository profile: {norm_repo}")
        db = connect_queue(args.state)
        try:
            targets = nominate_strip_targets_from_queue(
                db,
                repo=norm_repo,
                profile=profile,
                config=config,
                days=args.days,
                max_targets=args.max_targets,
            )
        finally:
            db.close()

        scfg = StripConfig(
            min_files=args.min_files,
            min_stripped_lines=args.min_lines,
            strip_globs=tuple(args.strip_glob or ()),
            whitebox_policy=args.whitebox_policy,
            recent_days=args.days,
        )
        verifier = LocalPytestVerifier(
            python_by_repo={norm_repo: profile.python_executable}
            if profile.python_executable
            else {}
        )
        pipe = LiveEvalPipeline(
            config=config,
            llm=OpenAICompatibleProvider(api_key="unused"),
            verifier=verifier,
        )
        built: list[dict[str, object]] = []
        for target in targets:
            dest = args.out / str(target["task_id"])
            try:
                pkg_dir = build_stripped_task_package(
                    args.checkout,
                    dest,
                    task_id=str(target["task_id"]),
                    profile=profile,
                    f2p_selectors=list(target["f2p_selectors"]),
                    strip_config=scfg,
                    engine_config=config,
                )
                meta = json.loads((pkg_dir / "source.json").read_text(encoding="utf-8"))
                row: dict[str, object] = {
                    "task_id": target["task_id"],
                    "status": "built",
                    "task_dir": str(pkg_dir),
                    "merged_prs": target["merged_prs"],
                    "stripped_summary": meta.get("stripped_summary"),
                }
                if args.verify:
                    skey = task_fingerprint(pkg_dir, verifier_salt=verifier.identity)
                    ev = pipe.pre_calibrate(pkg_dir, args.out / ".verify-cache", skey)
                    row["pre_calibration"] = {
                        "baseline": ev["baseline"]["verdict"],
                        "gold": ev["gold"]["verdict"],
                        "p2p_pruning": ev.get("p2p_pruning"),
                    }
            except Exception as exc:
                row = {
                    "task_id": target["task_id"],
                    "status": "skipped",
                    "error": str(exc),
                    "merged_prs": target["merged_prs"],
                }
            built.append(row)
        print(
            json.dumps(
                {"repo": norm_repo, "days": args.days, "targets": built},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "review-mine":
        repos = args.repo or ["pytest-dev/pytest", "astral-sh/ruff", "sgl-project/sglang"]
        payload = mine_review_candidates(
            repos,
            days=args.days,
            max_prs=args.max_prs,
            per_repo=args.per_repo,
            seed=args.seed,
            out_path=args.out,
            pr_numbers=args.pr_number or None,
            hardware_filter=not args.no_hardware_filter,
            technical_only=args.technical_only,
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "technical_only": args.technical_only,
                    "total_selected": payload["total_selected"],
                    "dropped": len(payload.get("dropped") or []),
                    "repo_stats": payload["repo_stats"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "review-pack":
        raw = json.loads(args.candidates.read_text(encoding="utf-8"))
        cands = [candidate_from_dict(c) for c in (raw.get("candidates") or [])]
        manifest = pack_review_candidates(
            cands,
            out_dir=args.out,
            repos_cache_dir=args.repos_cache,
            include_after_fix=args.with_after_fix,
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "total": manifest["total"],
                    "succeeded": manifest["succeeded"],
                    "failed": manifest["failed"],
                    "pairs": len(manifest.get("pairs") or []),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if manifest["failed"] == 0 else 1

    if args.command == "sandbox-audit":
        if args.out.exists():
            raise FileExistsError(args.out)
        result = audit_files(args.run_meta)
        atomic_write_json(args.out, result)
        print(json.dumps({"status": result["status"], "counts": result["counts"], "out": str(args.out)}))
        return int(result["status"] != "PASS")

    if args.command == "maintainer-layout-audit":
        if args.out.exists():
            raise FileExistsError(args.out)
        audit = archived_layout_audit(args.task_dir)
        atomic_write_json(args.out, audit)
        print(json.dumps(audit))
        return int(bool(audit["alerts"]))

    if args.command in {"maintainer-draft", "maintainer-standards", "maintainer-score"}:
        from stoiceval_live.engine.causal_review import process

        process(args)
        return 0

    if args.command == "maintainer-calibrate":
        from stoiceval_live.runtime.causal import freeze
        from stoiceval_live.runtime.causal_runner import run

        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        probe = args.curator_probe.read_text(encoding="utf-8")
        args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
        receipt = run(args.task_dir.resolve(), spec, probe)
        atomic_write_json(args.out / "receipt.json", receipt)
        package = freeze(spec, receipt, probe)
        atomic_write_json(args.out / "acceptance.json", package)
        print(package["digest"])
        return 0

    if args.command == "maintainer-replay":
        from stoiceval_live.engine.maintainer_replay import replay_regression

        if args.out.exists():
            raise FileExistsError(args.out)
        data = replay_regression(
            args.task_dir, load_run(args.run_meta), args.pr,
            json.loads(args.spec.read_text(encoding="utf-8")), args.curator_test.read_bytes(),
            plan=json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None,
            control=args.control.read_bytes() if args.control else None, repeats=args.repeats,
            finding_index=args.finding_index,
        )
        atomic_write_json(args.out, data)
        print(json.dumps({
            "task_id": data["task_id"], "scope": data["scope"], "replay_id": data["replay_id"],
            "observation": data["outcome"]["classification"], "out": str(args.out),
        }))
        return int(not data["qualifies_for_review"])

    if args.command == "maintainer-triage-challenges":
        from stoiceval_live.engine.challenge_triage import (
            collect_challenge_queue,
            render_challenge_queue_md,
            triage_challenges_with_witness,
        )

        bindings = {}
        queue = collect_challenge_queue(
            args.run_meta, args.tasks_root, models_to_redact=args.redact, bindings=bindings,
            ledger_dir=args.ledger_dir or args.out.parent / "private-issues",
        )
        if args.synthesize_witness:
            wdir = args.work_dir or (args.out.parent / "challenge_witnesses")
            queue["witness_triage"] = triage_challenges_with_witness(
                queue, args.tasks_root, wdir, bindings=bindings,
                plan=json.loads(args.plan.read_text()) if args.plan else None,
            )
        atomic_write_json(args.out, queue)
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(render_challenge_queue_md(queue), encoding="utf-8")
        print(json.dumps({"challenge_count": queue["challenge_count"], "out": str(args.out)}))
        return 0

    if args.command in {"maintainer-plan", "maintainer-report"}:
        if args.out.exists():
            raise FileExistsError(args.out)
        if args.command == "maintainer-plan":
            data = pilot_plan(args.task_dir, args.since, args.model, args.repeats, args.limit)
        else:
            data = analyze_pilot(
                json.loads(args.plan.read_text(encoding="utf-8")),
                [load_run(path) for path in args.run_meta],
                reviews=[json.loads(path.read_text(encoding="utf-8")) for path in args.review],
                replays=[json.loads(path.read_text(encoding="utf-8")) for path in args.replay],
                regrades=[json.loads(path.read_text(encoding="utf-8")) for path in args.regrade],
            )
            packet = data.pop("review_packet")
            if args.review_out:
                if args.review_out.exists() or args.review_out.resolve() == args.out.resolve():
                    raise FileExistsError(args.review_out)
                atomic_write_json(args.review_out, packet)
        atomic_write_json(args.out, data)
        print(json.dumps({
            "plan_id": data["plan_id"], "tasks": len(data["tasks"]), "out": str(args.out),
            "status": data.get("status", "PLANNED" if data["tasks"] else "HOLD"),
            "verified_tasks": data.get("verified_task_count", 0),
            **({key: data[key] for key in (
                "certification_status", "certified_mscore_scope", "certified_mscore",
                "semantic_status", "verified_pass_rate",
            )} if args.command == "maintainer-report" else {}),
        }))
        return int(not data["tasks"] or data.get("status") == "HOLD")

    if args.command == "behavior-index":
        library = BehaviorLibrary()
        for path in args.input:
            data = json.loads(path.read_text(encoding="utf-8"))
            library.include(data.get("behavior", data))
        if args.out.exists():
            raise FileExistsError(args.out)
        atomic_write_json(args.out, library.export())
        print(json.dumps({"contracts": len(library.contracts), "records": len(library.records)}))
        return 0

    if args.command in {"review-supervise", "review-smoke"}:
        require_draft(args.packages)
    if args.command == "review-pack-pairs":
        require_draft(args.out)

    if args.command == "review-calibrate":
        report = calibrate_witnesses(args.packages, args.witnesses, args.timeout)
        atomic_write_json(args.out, report)
        return int(not report["tasks"] or any(row["status"] != "verified" for row in report["tasks"]))

    if args.command == "review-freeze":
        release = freeze_review(args.packages, args.supervision, args.probe, args.out, args.evidence, since=args.since)
        print(json.dumps({"release_id": release["release_id"], "admitted": release["total"],
                          "excluded": len(release["excluded"]), "out": str(args.out)}))
        return int(not release["total"])

    if args.command == "review-eval" or (args.command == "review-compare" and args.run_both):
        if not args.exploratory:
            manifest = json.loads((args.packages / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("schema") != RELEASE_SCHEMA or not manifest.get("tasks") or not manifest.get("since"):
                raise SystemExit("Run review-freeze first, or use --exploratory for an unfrozen pilot")

    if args.command == "review-v6":
        from stoiceval_live.engine.review_v6 import compare_archives

        summary = compare_archives(args.packages, args.report, args.out, args.targets, args.ballots)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "review-grade":
        gt = json.loads((args.package / "ground_truth.json").read_text(encoding="utf-8"))
        verdict = ReviewVerdict.from_dict(json.loads(args.verdict.read_text(encoding="utf-8")))
        poc_ok = False
        poc_outcome: str | None = None
        poc_res = None
        if args.verify_poc and verdict.poc_patch.strip() and verdict.poc_test_cmd.strip():
            from stoiceval_live.runtime.review_grader import verify_review_poc

            poc_res = verify_review_poc(args.package, verdict, gt)
            poc_ok = bool(poc_res.get("verified"))
            poc_outcome = classify_poc_outcome(poc_res)
        elif args.verify_poc:
            poc_outcome = "no_poc"
        grade = grade_review_verdict(
            verdict,
            gt,
            poc_verified=poc_ok,
            poc_detail=poc_res,
            scoring_version=args.scoring_version,
        )
        payload = grade.to_dict()
        if poc_outcome is not None:
            payload["poc_outcome"] = poc_outcome
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "review-eval":
        _load_review_dotenv()
        api_base = _resolve_review_api_base(args.api_base)
        agent_mem = PitfallMemoryStore(args.memory_dir) if args.memory_dir else None
        if args.mode == "multi-agent":
            llm = OpenAICompatibleProvider(api_base=api_base)
            hitl_handler: HitlHandler | None = None
            if args.hitl == "cli":
                hitl_handler = CliInteractiveHitlHandler()
            elif args.hitl == "checkpoint":
                hitl_handler = CheckpointHitlHandler(args.hitl_checkpoint_dir)
            report = run_multi_agent_review_eval(
                args.packages,
                llm=llm,
                model=args.model,
                effort=args.effort,
                review_depth=args.review_depth,
                repo_profiles=load_repo_profiles(args.profiles),
                finder_models=tuple(args.finder_model or ()),
                voter_models=tuple(args.voter_model or ()),
                voter_count=max(1, args.voter_count),
                task_ids=args.task_id or None,
                verify_poc=not args.no_poc,
                timeout_sec=args.timeout,
                workers=args.workers,
                resume=args.resume,
                approved_from=args.approved_from,
                agent_memory=agent_mem,
                repository_memory=args.repository_memory,
                lang=args.lang,
                scoring_version=args.scoring_version,
                require_pairs=args.require_pairs,
                out_path=args.out,
                trace_dir=args.trace_dir,
                hitl_handler=hitl_handler,
                hitl_signoff=args.hitl_signoff,
                token_efficient=args.token_efficient,
            )
            out_summary: dict[str, object] = {
                "mode": report["mode"],
                "official": report.get("official"),
                "memory_policy": report.get("memory_policy"),
                "memory_digest": report.get("memory_digest"),
                "scoring_version": report.get("scoring_version"),
                "summary": report["summary"],
                "by_risk_tier": report["by_risk_tier"],
                "multi_agent_stats": report["multi_agent_stats"],
            }
            if "pair_summary" in report:
                out_summary["pair_summary"] = report["pair_summary"]
            print(json.dumps(out_summary, indent=2, ensure_ascii=False))
            return 0
        report = run_codex_review_eval(
            args.packages,
            model=args.model,
            api_base=api_base,
            reasoning_effort=args.effort,
            task_ids=args.task_id or None,
            verify_poc=not args.no_poc,
            timeout_sec=args.timeout,
            workers=args.workers,
            resume=args.resume,
            approved_from=args.approved_from,
            agent_memory=agent_mem,
            repository_memory=args.repository_memory,
            scoring_version=args.scoring_version,
            require_pairs=args.require_pairs,
            out_path=args.out,
        )
        codex_out: dict[str, object] = {
            "official": report.get("official"),
            "memory_policy": report.get("memory_policy"),
            "memory_digest": report.get("memory_digest"),
            "scoring_version": report.get("scoring_version"),
            "summary": report["summary"],
        }
        if "pair_summary" in report:
            codex_out["pair_summary"] = report["pair_summary"]
        print(json.dumps(codex_out, indent=2, ensure_ascii=False))
        return 0

    if args.command == "review-supervise":
        _load_review_dotenv()
        api_base = _resolve_review_api_base(args.api_base)
        llm = OpenAICompatibleProvider(api_base=api_base)
        report = supervise_review_batch(
            args.packages,
            llm=llm,
            model=_resolve_review_model(args.model),
            effort=args.effort,
            lang=args.lang,
            memory_dir=args.memory_dir,
            workers=args.workers,
            task_ids=args.task_id or None,
            apply_revisions=args.apply_revisions,
            out_path=args.out,
            timeout_sec=args.timeout,
            multi_agent=args.multi_agent,
            review_depth=args.review_depth,
            repo_profiles=load_repo_profiles(args.profiles),
            finder_models=tuple(args.finder_model or ()),
            voter_models=tuple(args.voter_model or ()),
            voter_count=max(1, args.voter_count),
            label_effort=args.label_effort,
            skeptic_model=args.skeptic_model,
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "counts": report["counts"],
                    "by_risk_tier": report["by_risk_tier"],
                    "multi_agent_stats": report["multi_agent_stats"],
                    "memory_facts_total": report["memory_facts_total"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "review-arbitrate":
        _load_review_dotenv()
        api_base = _resolve_review_api_base(args.api_base)
        llm = OpenAICompatibleProvider(api_base=api_base)
        report = arbitrate_review_reports(
            args.packages,
            list(args.report),
            llm=llm,
            model=_resolve_review_model(args.model),
            effort=args.effort,
            lang=args.lang,
            memory_dir=args.memory_dir,
            workers=args.workers,
            out_path=args.out,
            timeout_sec=args.timeout,
        )
        print(
            json.dumps(
                {"out": str(args.out), "summary": report["summary"]},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "review-probe":
        _load_review_dotenv()
        api_base = _resolve_review_api_base(args.api_base)
        report = probe_latent_defects(
            args.packages,
            model=args.model,
            api_base=api_base,
            approved_from=args.approved_from,
            labels=tuple(args.labels or ["merge_ready"]),
            effort=args.effort,
            timeout_sec=args.timeout,
            workers=args.workers,
            memory_dir=args.memory_dir,
            out_path=args.out,
        )
        print(json.dumps({"out": str(args.out), "counts": report["counts"]}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "review-smoke":
        report = smoke_review_packages(
            args.packages,
            task_ids=args.task_id or None,
            timeout_sec=args.timeout,
            out_path=args.out,
        )
        print(json.dumps(report["counts"], indent=2, ensure_ascii=False))
        return 0

    if args.command == "review-reverify":
        report = reverify_review_report(
            args.packages,
            args.report,
            task_ids=args.task_id or None,
            local_only=not args.include_gpu,
            timeout_sec=args.timeout,
            scoring_version=args.scoring_version,
            out_path=args.out,
        )
        rev_out: dict[str, object] = {
            "out": str(args.out) if args.out is not None else None,
            "scoring_version": report.get("scoring_version"),
            "summary": report["summary"],
        }
        if "pair_summary" in report:
            rev_out["pair_summary"] = report["pair_summary"]
        print(json.dumps(rev_out, indent=2, ensure_ascii=False))
        return 0

    if args.command == "review-pack-pairs":
        manifest = build_fix_pairs(
            args.packages,
            out_dir=args.out,
            repos_cache_dir=args.repos_cache,
            task_ids=args.task_id or None,
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "total": manifest["total"],
                    "succeeded": manifest["succeeded"],
                    "failed": manifest["failed"],
                    "pairs": len(manifest["pairs"]),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if manifest["failed"] == 0 else 1

    if args.command == "review-resume":
        dec_path = save_hitl_decision(
            args.checkpoint,
            HitlResponse(
                action=args.action,
                note=args.note,
                selected_finding_ids=list(args.finding_id or []),
            ),
        )
        print(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "decision_path": str(dec_path),
                    "action": args.action,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "review-trace":
        msgs = load_messages(args.trace)
        summary = summarize_trace(msgs)
        mermaid = export_mermaid_sequence(msgs)
        if args.mermaid_out is not None:
            atomic_write_text(args.mermaid_out, f"```mermaid\n{mermaid}```\n")
            print(
                json.dumps(
                    {
                        "trace": str(args.trace),
                        "mermaid_out": str(args.mermaid_out),
                        "summary": summary,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            print("\n```mermaid\n" + mermaid + "```")
        return 0

    if args.command == "review-compare":
        if args.run_both:
            if not args.model:
                raise SystemExit("--run-both requires --model")
            _load_review_dotenv()
            api_base = _resolve_review_api_base(args.api_base)
            llm = OpenAICompatibleProvider(api_base=api_base)
            agent_mem = PitfallMemoryStore(args.memory_dir) if args.memory_dir else None
            comp = run_single_vs_multi_compare(
                args.packages,
                llm=llm,
                model=args.model,
                effort=args.effort,
                multi_depth=args.multi_depth,
                scoring_version=args.scoring_version,
                voter_count=max(1, args.voter_count),
                max_panel_workers=max(1, args.max_panel_workers),
                repo_profiles=load_repo_profiles(args.profiles),
                task_ids=args.task_id or None,
                approved_from=args.approved_from,
                arbitration_path=args.arbitration,
                agent_memory=agent_mem,
                repository_memory=args.repository_memory,
                verify_poc=not args.no_poc,
                workers=args.workers,
                token_efficient=args.token_efficient,
                lang=args.lang,
                out_dir=args.out_dir,
            )
            print(
                json.dumps(
                    {
                        "out_dir": str(args.out_dir),
                        "report": str(args.out_dir / "COMPARISON_REPORT.md"),
                        "head_to_head": comp["head_to_head"],
                        "subsets": {
                            k: {
                                "count": v["count"],
                                "baseline_pct": v["baseline"]["percentage_score"],
                                "multi_agent_pct": v["multi_agent"]["percentage_score"],
                                "delta_pct": v["delta"]["percentage_score"],
                            }
                            for k, v in comp["subsets"].items()
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        if args.baseline is None or args.multi_agent is None:
            raise SystemExit("Provide --baseline and --multi-agent, or use --run-both")
        base_rep = json.loads(args.baseline.read_text(encoding="utf-8"))
        ma_rep = json.loads(args.multi_agent.read_text(encoding="utf-8"))
        arb_rep = (
            json.loads(args.arbitration.read_text(encoding="utf-8"))
            if args.arbitration is not None and args.arbitration.is_file()
            else None
        )
        mermaid_seq = (
            export_mermaid_sequence(load_messages(args.mermaid_trace))
            if args.mermaid_trace is not None and args.mermaid_trace.is_file()
            else None
        )
        pricing_tbl = load_pricing_table(
            args.pricing,
            input_per_m=args.cost_input_per_m,
            output_per_m=args.cost_output_per_m,
        ) if (args.pricing or args.cost_input_per_m is not None or args.cost_output_per_m is not None) else None
        b_reps = [base_rep] + [
            json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline_repeat or ())
        ]
        m_reps = [ma_rep] + [
            json.loads(p.read_text(encoding="utf-8")) for p in (args.multi_agent_repeat or ())
        ]
        comp = compare_review_reports(
            base_rep,
            ma_rep,
            arbitration_report=arb_rep,
            baseline_replicates=b_reps if len(b_reps) > 1 else None,
            multi_agent_replicates=m_reps if len(m_reps) > 1 else None,
            expected_delta=args.expected_delta,
            pricing_table=pricing_tbl,
        )
        md = render_comparison_markdown(comp, mermaid_sequence=mermaid_seq)
        if args.json_out is not None:
            atomic_write_json(args.json_out, comp)
        if args.out is not None:
            atomic_write_text(args.out, md)
            print(
                json.dumps(
                    {
                        "out": str(args.out),
                        "head_to_head": comp["head_to_head"],
                        "subsets": {
                            k: {
                                "count": v["count"],
                                "baseline_pct": v["baseline"]["percentage_score"],
                                "multi_agent_pct": v["multi_agent"]["percentage_score"],
                                "delta_pct": v["delta"]["percentage_score"],
                            }
                            for k, v in comp["subsets"].items()
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(md)
        return 0

    if args.command == "review-noise-floor":
        if args.run_repeats and args.run_repeats > 0:
            if not args.model:
                raise SystemExit("--run-repeats requires --model")
            _load_review_dotenv()
            api_base = _resolve_review_api_base(args.api_base)
            llm = OpenAICompatibleProvider(api_base=api_base)
            agent_mem = PitfallMemoryStore(args.memory_dir) if args.memory_dir else None
            noise = run_noise_floor_eval(
                args.packages,
                llm=llm,
                model=args.model,
                repeats=args.run_repeats,
                effort=args.effort,
                review_depth=args.review_depth,
                voter_count=max(1, args.voter_count),
                repo_profiles=load_repo_profiles(args.profiles),
                task_ids=args.task_id or None,
                approved_from=args.approved_from,
                agent_memory=agent_mem,
                verify_poc=not args.no_poc,
                workers=args.workers,
                resume=args.resume,
                token_efficient=args.token_efficient,
                scoring_version=args.scoring_version,
                lang=args.lang,
                expected_delta=args.expected_delta,
                out_dir=args.out_dir,
            )
            print(
                json.dumps(
                    {
                        "out_dir": str(args.out_dir),
                        "verdict": noise["verdict"],
                        "mde_95_single_run": noise["mde_95_single_run"],
                        "decision_flip_rate": noise["decision_flip_rate"],
                        "recommended_repeats": noise["recommended_repeats"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0 if noise["gate_pass"] is not False else 2

        if len(args.report) < 2:
            raise SystemExit("Provide at least 2 --report files, or use --run-repeats N")
        reps = [json.loads(p.read_text(encoding="utf-8")) for p in args.report]
        noise = compute_noise_floor(reps, expected_delta=args.expected_delta)
        md = render_noise_floor_markdown(noise)
        if args.json_out is not None:
            atomic_write_json(args.json_out, noise)
        if args.out is not None:
            atomic_write_text(args.out, md)
            print(
                json.dumps(
                    {
                        "out": str(args.out),
                        "verdict": noise["verdict"],
                        "mde_95_single_run": noise["mde_95_single_run"],
                        "decision_flip_rate": noise["decision_flip_rate"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(md)
        return 0 if noise["gate_pass"] is not False else 2

    if args.command == "review-diagnose":
        if args.run_effort_ladder:
            if not args.model:
                raise SystemExit("--run-effort-ladder requires --model")
            _load_review_dotenv()
            api_base = _resolve_review_api_base(args.api_base)
            llm = OpenAICompatibleProvider(api_base=api_base)
            efforts = tuple(e.strip() for e in args.efforts.split(",") if e.strip())
            diag = run_effort_ladder_diagnose(
                args.packages,
                llm=llm,
                model=args.model,
                efforts=efforts,
                review_depth=args.review_depth,
                voter_count=max(1, args.voter_count),
                repo_profiles=load_repo_profiles(args.profiles),
                task_ids=args.task_id or None,
                approved_from=args.approved_from,
                verify_poc=not args.no_poc,
                workers=args.workers,
                token_efficient=args.token_efficient,
                scoring_version=args.scoring_version,
                lang=args.lang,
                out_dir=args.out_dir,
            )
            print(
                json.dumps(
                    {
                        "out_dir": str(args.out_dir),
                        "health": diag["health"],
                        "finding_codes": [f["code"] for f in diag["findings"]],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        if not args.report:
            raise SystemExit("Provide at least 1 --report file, or use --run-effort-ladder")
        reps = [json.loads(p.read_text(encoding="utf-8")) for p in args.report]
        diag = diagnose_review_reports(
            reps,
            labels=list(args.label or ()),
            saturation_ceiling=args.saturation,
            max_tie_rate=args.max_tie_rate,
        )
        md = render_diagnostics_markdown(diag)
        if args.json_out is not None:
            atomic_write_json(args.json_out, diag)
        if args.out is not None:
            atomic_write_text(args.out, md)
            print(
                json.dumps(
                    {
                        "out": str(args.out),
                        "health": diag["health"],
                        "finding_codes": [f["code"] for f in diag["findings"]],
                        "all_fail_count": diag["all_fail_count"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(md)
        return 0

    if args.command == "review-memory-gate":
        if args.split_only:
            split = split_packages_temporally(
                args.packages,
                train_ratio=args.train_ratio,
                cutoff_ts=args.cutoff_ts,
                stratify_by_repo=args.stratify_by_repo,
                approved_from=args.approved_from,
            )
            if args.out is not None:
                atomic_write_json(args.out, split)
            print(json.dumps(split, indent=2, ensure_ascii=False))
            return 0

        mem = PitfallMemoryStore(args.memory_dir)
        if args.audit_hygiene:
            audit = mem.audit_hygiene(quarantine=args.quarantine)
            if args.out is not None:
                atomic_write_json(args.out, audit)
            print(json.dumps(audit, indent=2, ensure_ascii=False))
            return 0 if audit["violating_count"] == 0 else 2

        if not all((args.baseline_train, args.candidate_train, args.baseline_test, args.candidate_test)):
            raise SystemExit(
                "Provide --baseline-train, --candidate-train, --baseline-test, --candidate-test "
                "(or use --split-only / --audit-hygiene)"
            )
        gate_res = evaluate_memory_promotion(
            memory=mem,
            candidate_fact_ids=list(args.fact_id or ()),
            baseline_train_report=json.loads(args.baseline_train.read_text(encoding="utf-8")),
            candidate_train_report=json.loads(args.candidate_train.read_text(encoding="utf-8")),
            baseline_test_report=json.loads(args.baseline_test.read_text(encoding="utf-8")),
            candidate_test_report=json.loads(args.candidate_test.read_text(encoding="utf-8")),
            tolerance=args.tolerance,
            require_both_positive=not args.allow_non_regression,
            noise_floor_mde=args.noise_mde,
            strict_noise_gate=args.strict_noise_gate,
            apply=not args.dry_run,
            ledger_path=args.ledger,
        )
        md = render_memory_gate_markdown(gate_res)
        if args.json_out is not None:
            atomic_write_json(args.json_out, gate_res)
        if args.out is not None:
            atomic_write_text(args.out, md)
            print(json.dumps({"out": str(args.out), "decision": gate_res["decision"], "reason": gate_res["reason"]}, indent=2))
        else:
            print(md)
        return 0 if gate_res["decision"] == "PROMOTE" else 2

    if args.command == "review-hillclimb-cost":
        pricing_tbl = load_pricing_table(
            args.pricing,
            input_per_m=args.cost_input_per_m,
            output_per_m=args.cost_output_per_m,
        )
        split_obj = (
            json.loads(args.split.read_text(encoding="utf-8"))
            if args.split is not None and args.split.is_file()
            else None
        )
        if args.run_live:
            if not args.model:
                raise SystemExit("--run-live requires --model")
            _load_review_dotenv()
            api_base = _resolve_review_api_base(args.api_base)
            llm = OpenAICompatibleProvider(api_base=api_base)
            ladder = tuple(m.strip() for m in args.model_ladder.split(",") if m.strip())
            res = run_cost_hillclimb(
                args.packages,
                start_config=ReviewAgentConfig(
                    model=args.model,
                    effort=args.effort,
                    review_depth=args.review_depth,
                    voter_count=max(1, args.voter_count),
                    token_efficient=args.token_efficient,
                ),
                split=split_obj,
                train_ratio=args.train_ratio,
                model_ladder=ladder,
                max_steps=args.max_steps,
                stagnation_limit=args.stagnation_limit,
                max_score_drop=args.max_score_drop,
                max_fp_increase=args.max_fp_increase,
                pricing_table=pricing_tbl,
                llm=llm,
                repo_profiles=load_repo_profiles(args.profiles),
                approved_from=args.approved_from,
                verify_poc=not args.no_poc,
                workers=args.workers,
                scoring_version=args.scoring_version,
                lang=args.lang,
                out_dir=args.out_dir,
                ledger_path=args.ledger,
            )
            print(
                json.dumps(
                    {
                        "out_dir": str(args.out_dir),
                        "stopped_reason": res["stopped_reason"],
                        "best_config": res["best_config"],
                        "frontier_count": len(res["frontier"]),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        if not args.report:
            raise SystemExit("Provide at least 1 --report (path or label=path), or use --run-live")
        labeled: list[tuple[str, dict[str, Any]]] = []
        for raw in args.report:
            if "=" in raw:
                lbl, path_str = raw.split("=", 1)
            else:
                p = Path(raw)
                lbl, path_str = p.stem, raw
            labeled.append((lbl.strip(), json.loads(Path(path_str).read_text(encoding="utf-8"))))
        pareto = analyze_cost_pareto(labeled, split=split_obj, pricing_table=pricing_tbl)
        md = render_cost_pareto_markdown(pareto)
        if args.json_out is not None:
            atomic_write_json(args.json_out, pareto)
        if args.out is not None:
            atomic_write_text(args.out, md)
            print(json.dumps({"out": str(args.out), "frontier_labels": [f["label"] for f in pareto["frontier"]]}, indent=2))
        else:
            print(md)
        return 0

    if args.command == "discovery-collect":
        from stoiceval_live.sidecar.upstream_discovery import collect_discoveries

        res = collect_discoveries(
            list(args.report),
            args.packages,
            args.out,
            include_all_verified_blocks=args.include_all_verified_blocks,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-collect-maintainer":
        from stoiceval_live.sidecar.upstream_discovery import collect_maintainer_discoveries

        poc_map = json.loads(args.poc_map.read_text(encoding="utf-8"))
        res = collect_maintainer_discoveries(
            list(args.grade_json),
            list(args.task_dir),
            args.out,
            poc_map=poc_map,
            source_model=args.source_model,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-dedup":
        from stoiceval_live.sidecar.upstream_discovery import dedup_discoveries

        res = dedup_discoveries(
            args.store,
            discovery_ids=args.discovery_id or None,
        )
        print(
            json.dumps(
                {
                    "total": res["total"],
                    "duplicates_found": res["duplicates_found"],
                    "clean": res["clean"],
                    "matches": [
                        {
                            "discovery_id": r["discovery_id"],
                            "duplicate_found": r["duplicate_found"],
                            "matched_issue": r.get("matched_issue"),
                        }
                        for r in res["results"]
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "discovery-verify-head":
        from stoiceval_live.runtime.review_grader import WSL2GpuRunner
        from stoiceval_live.sidecar.upstream_discovery import verify_discoveries_on_head

        checkouts: dict[str, Path] = {}
        for spec in args.repo_checkout:
            if "=" not in spec:
                raise SystemExit(f"Invalid --repo-checkout '{spec}': expected 'owner/repo=/path'")
            r_name, r_path = spec.split("=", 1)
            checkouts[r_name.strip()] = Path(r_path.strip())
        ssh_target = args.remote_ssh_target or os.environ.get("STOICEVAL_GPU_SSH_TARGET")
        remote_runner = (
            WSL2GpuRunner(
                ssh_target=ssh_target,
                wsl_distro=args.remote_wsl_distro,
                remote_venv=args.remote_venv,
                timeout_sec=max(args.timeout, 420),
            )
            if ssh_target
            else None
        )
        res = verify_discoveries_on_head(
            args.store,
            discovery_ids=args.discovery_id or None,
            repos_cache=args.repos_cache,
            repo_checkouts=checkouts or None,
            timeout_sec=args.timeout,
            remote_runner=remote_runner,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-review":
        from stoiceval_live.adapters.llm import GeminiStudioProvider
        from stoiceval_live.sidecar.upstream_discovery import review_discoveries

        _load_review_dotenv()
        chosen_model = args.model or (
            GeminiStudioProvider.DEFAULT_MODEL if args.provider == "gemini" else _resolve_review_model(None)
        )
        use_gemini = args.provider == "gemini" or (args.provider == "auto" and str(chosen_model).startswith("gemini-"))
        llm = (
            GeminiStudioProvider(api_base=args.api_base)
            if use_gemini
            else OpenAICompatibleProvider(api_base=_resolve_review_api_base(args.api_base))
        )
        res = review_discoveries(
            args.store,
            discovery_ids=args.discovery_id or None,
            llm=llm,
            model=chosen_model,
            effort=args.effort,
            check_duplicates=not args.no_duplicate_check,
            include_already_fixed=args.include_already_fixed,
            timeout_sec=args.timeout,
            lang=args.lang,
        )
        print(json.dumps({"total": res["total"], "counts": res["counts"]}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-publish":
        from stoiceval_live.sidecar.upstream_discovery import publish_discovery_issue

        res = publish_discovery_issue(
            args.store,
            args.discovery_id,
            dry_run=not args.confirm_publish,
            confirm_publish=args.confirm_publish,
            allow_needs_human=args.allow_needs_human,
            check_duplicates=not args.skip_duplicate_check,
            target_repo=args.target_repo,
            labels=list(args.label or []),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-status":
        from stoiceval_live.sidecar.upstream_discovery import load_discovery_index

        idx = load_discovery_index(args.store)
        print(json.dumps(idx, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-send-jules":
        from stoiceval_live.sidecar.upstream_discovery import send_discovery_to_jules

        res = send_discovery_to_jules(
            args.store,
            args.discovery_id,
            fork_owner=args.fork_owner,
            target_repo=args.target_repo,
            dry_run=not args.confirm_send,
            confirm_send=args.confirm_send,
            allow_needs_human=args.allow_needs_human,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-pull-jules":
        from stoiceval_live.sidecar.upstream_discovery import pull_jules_result

        res = pull_jules_result(
            args.store,
            args.discovery_id,
            session_id=args.session_id,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "discovery-experience":
        from stoiceval_live.sidecar.upstream_discovery import (
            backfill_experience_ledger,
            rebuild_experience_summary,
        )

        res = backfill_experience_ledger(args.store) if args.rebuild else rebuild_experience_summary(args.store)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "authoring-kb-dream":
        from stoiceval_live.memory.authoring_dream import AuthoringDreamKB, render_authoring_kb_guidance
        from stoiceval_live.memory.authoring_tracedance import mine_authoring_badcases

        kb = AuthoringDreamKB(args.kb_dir)
        if args.promote_version:
            res = kb.promote_staged(args.promote_version)
        elif args.rollback_version:
            res = kb.rollback_to(args.rollback_version)
        elif args.retrieve:
            snap_hash, rules = kb.retrieve_for_authoring(
                repo=args.repo,
                runner=args.runner,
                mode=args.mode,
                task_id=args.task_id,
                pr_number=args.pr_number,
                paths=args.path,
                query_text=args.query,
                as_of_ts=args.cutoff_ts,
                max_chars=args.max_chars,
            )
            res = {
                "snapshot_hash": snap_hash,
                "rule_count": len(rules),
                "rules": rules,
                "prompt_block": render_authoring_kb_guidance(rules, snap_hash),
            }
        else:
            if not args.input:
                raise SystemExit("--input is required when running a Dream mining/consolidation cycle")
            mined = mine_authoring_badcases(args.input)
            dream_res = kb.run_dream_cycle(mined["badcases"], auto_promote=not args.no_promote)
            res = {
                "tracedance_mining": {k: v for k, v in mined.items() if k != "badcases"},
                "dream_consolidation": dream_res,
            }
        if args.out_json:
            atomic_write_json(args.out_json, res)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "authoring-ab":
        from stoiceval_live.engine.authoring_ab import (
            build_authoring_ab_plan,
            discover_candidates_for_ab,
            evaluate_authoring_ab,
            render_authoring_ab_markdown,
        )

        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.control_report or args.treatment_report:
            def _flatten_trials(paths: list[Path]) -> list[dict[str, Any]]:
                rows: list[dict[str, Any]] = []
                for p in paths:
                    payload = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(payload, list):
                        rows.extend(x for x in payload if isinstance(x, dict))
                    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
                        tid = payload.get("task_id")
                        repo = (payload.get("route") or {}).get("repo") or payload.get("repo")
                        mode = payload.get("mode")
                        for item in payload["results"]:
                            if isinstance(item, dict):
                                rows.append({"task_id": tid, "repo": repo, "mode": mode, **item})
                    elif isinstance(payload, dict):
                        rows.append(payload)
                return rows

            skeptic = (
                json.loads(args.skeptic_report.read_text(encoding="utf-8"))
                if args.skeptic_report and args.skeptic_report.is_file()
                else None
            )
            rep = evaluate_authoring_ab(
                control_trials=_flatten_trials(args.control_report),
                treatment_trials=_flatten_trials(args.treatment_report),
                design=args.design,
                skeptic_verdicts=skeptic if isinstance(skeptic, list) else None,
                kb_dir=args.kb_dir,
                record_kb_feedback=args.record_feedback,
            )
            atomic_write_json(args.out_dir / "ab_summary.json", rep)
            atomic_write_text(args.out_dir / "ab_report.md", render_authoring_ab_markdown(rep))
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0

        modes = tuple(args.mode) if args.mode else ("a_feature", "b_trap", "probe_type_a")
        units = discover_candidates_for_ab(
            task_dirs=args.task_dir,
            candidate_jsonls=args.candidates_jsonl,
            modes=modes,
        )
        plan = build_authoring_ab_plan(
            units,
            kb_dir=args.kb_dir,
            design=args.design,
            seed=args.seed,
            cutoff_ts=args.cutoff_ts,
        )
        atomic_write_json(args.out_dir / "ab_plan.json", plan)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    return 1


def _resolve_review_api_base(explicit: str | None) -> str:
    return (
        explicit
        or os.environ.get("STOICEVAL_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )


def _resolve_review_model(explicit: str | None) -> str:
    return (
        explicit
        or os.environ.get("STOICEVAL_REVIEW_MODEL")
        or os.environ.get("STOICEVAL_MODEL")
        or "gpt-4.1"
    )


def _load_review_dotenv() -> None:
    env_file = Path(".env")
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


if __name__ == "__main__":
    sys.exit(main())
