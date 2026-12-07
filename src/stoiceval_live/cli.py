"""Command-line interface for stoiceval-live."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from stoiceval_live.adapters.llm import OpenAICompatibleProvider
from stoiceval_live.adapters.solver import CommandSolverAdapter, SolverAdapter
from stoiceval_live.config import EngineConfig, load_repo_profiles
from stoiceval_live.engine.pipeline import LiveEvalPipeline
from stoiceval_live.engine.review_compare import (
    compare_review_reports,
    render_comparison_markdown,
    run_single_vs_multi_compare,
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
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.packager import export_blind_release, export_harbor_task
from stoiceval_live.runtime.review_grader import (
    ReviewVerdict,
    classify_poc_outcome,
    grade_review_verdict,
)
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
from stoiceval_live.utils import UTC, atomic_write_json, atomic_write_text, task_fingerprint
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
    rmine_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-candidates.json"))

    rpack_p = sub.add_parser("review-pack", help="Build history-carved blind review packages.")
    rpack_p.add_argument("--candidates", type=Path, required=True, help="JSON from review-mine")
    rpack_p.add_argument("--out", type=Path, default=Path(".stoiceval/review-packages"))
    rpack_p.add_argument("--repos-cache", type=Path, default=Path(".stoiceval/repos"))

    rgrade_p = sub.add_parser("review-grade", help="Grade a structured PR review verdict JSON.")
    rgrade_p.add_argument("--package", type=Path, required=True, help="Packaged task directory")
    rgrade_p.add_argument("--verdict", type=Path, required=True, help="Verdict JSON file")
    rgrade_p.add_argument("--verify-poc", action="store_true", help="Run executable PoC verification")

    reval_p = sub.add_parser("review-eval", help="Run blind PR review eval on packaged tasks.")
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
    reval_p.add_argument("--out", type=Path, default=None)

    rsup_p = sub.add_parser("review-supervise", help="Run StoicEval Reviewer Gate on review packages.")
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
        help="Write sanitized revised_instruction to blind/PR_CONTEXT.md and approve revised tasks",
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
    rcmp_p.add_argument("--arbitration", type=Path, default=None, help="Optional arbitration JSON for Clean split")
    rcmp_p.add_argument("--mermaid-trace", type=Path, default=None, help="Optional messages.jsonl for Mermaid")
    rcmp_p.add_argument("--out", type=Path, default=None, help="Optional Markdown report output path")
    rcmp_p.add_argument("--json-out", type=Path, default=None, help="Optional JSON comparison output path")
    rcmp_p.add_argument("--run-both", action="store_true", help="Run matched single vs multi eval live")
    rcmp_p.add_argument("--packages", type=Path, default=Path(".stoiceval/review-packages"))
    rcmp_p.add_argument("--model", default=None, help="Model ID for --run-both")
    rcmp_p.add_argument("--api-base", default=None)
    rcmp_p.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    rcmp_p.add_argument("--multi-depth", default="deep", choices=("auto", "quick", "standard", "deep"))
    rcmp_p.add_argument("--voter-count", type=int, default=2)
    rcmp_p.add_argument("--profiles", type=Path, default=None)
    rcmp_p.add_argument("--approved-from", type=Path, default=None)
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

    return parser


def _parse_solvers(specs: list[str]) -> list[SolverAdapter]:
    solvers: list[SolverAdapter] = []
    for raw in specs:
        if "=" not in raw:
            raise SystemExit(f"Invalid --solver '{raw}': expected 'name=command template'")
        name, cmd = raw.split("=", 1)
        solvers.append(CommandSolverAdapter(name.strip(), cmd.strip()))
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
    if args.docker:
        images = {
            repo: prof.docker_image
            for repo, prof in config.repo_profiles.items()
            if prof.docker_image
        }
        verifier = DockerPytestVerifier(image_by_repo=images)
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
        solvers=_parse_solvers(args.solver),
        memory_store=memory,
        coverage_index=cov_index,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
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
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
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
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "total": manifest["total"],
                    "succeeded": manifest["succeeded"],
                    "failed": manifest["failed"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if manifest["failed"] == 0 else 1

    if args.command == "review-grade":
        gt = json.loads((args.package / "ground_truth.json").read_text(encoding="utf-8"))
        verdict = ReviewVerdict.from_dict(json.loads(args.verdict.read_text(encoding="utf-8")))
        poc_ok = False
        poc_outcome: str | None = None
        if args.verify_poc and verdict.poc_patch.strip() and verdict.poc_test_cmd.strip():
            from stoiceval_live.runtime.review_grader import verify_review_poc

            poc_res = verify_review_poc(args.package, verdict, gt)
            poc_ok = bool(poc_res.get("verified"))
            poc_outcome = classify_poc_outcome(poc_res)
        elif args.verify_poc:
            poc_outcome = "no_poc"
        grade = grade_review_verdict(verdict, gt, poc_verified=poc_ok)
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
                lang=args.lang,
                out_path=args.out,
                trace_dir=args.trace_dir,
                hitl_handler=hitl_handler,
                hitl_signoff=args.hitl_signoff,
                token_efficient=args.token_efficient,
            )
            print(
                json.dumps(
                    {
                        "mode": report["mode"],
                        "summary": report["summary"],
                        "by_risk_tier": report["by_risk_tier"],
                        "multi_agent_stats": report["multi_agent_stats"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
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
            out_path=args.out,
        )
        print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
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
            out_path=args.out,
        )
        print(
            json.dumps(
                {
                    "out": str(args.out) if args.out is not None else None,
                    "summary": report["summary"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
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
                voter_count=max(1, args.voter_count),
                max_panel_workers=max(1, args.max_panel_workers),
                repo_profiles=load_repo_profiles(args.profiles),
                task_ids=args.task_id or None,
                approved_from=args.approved_from,
                arbitration_path=args.arbitration,
                agent_memory=agent_mem,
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
        comp = compare_review_reports(base_rep, ma_rep, arbitration_report=arb_rep)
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
