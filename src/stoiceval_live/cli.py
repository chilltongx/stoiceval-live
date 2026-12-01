"""Command-line interface for stoiceval-live."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from stoiceval_live.adapters.llm import OpenAICompatibleProvider
from stoiceval_live.adapters.solver import CommandSolverAdapter, SolverAdapter
from stoiceval_live.config import EngineConfig
from stoiceval_live.engine.pipeline import LiveEvalPipeline
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.packager import export_blind_release, export_harbor_task
from stoiceval_live.runtime.verifier import DockerPytestVerifier, LocalPytestVerifier
from stoiceval_live.utils import UTC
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

    exp_p = sub.add_parser("export-blind", help="Export an approved release as a blind workspace.")
    exp_p.add_argument("index", type=Path)
    exp_p.add_argument("task_id")
    exp_p.add_argument("destination", type=Path)
    exp_p.add_argument("--allow-ineligible", action="store_true")

    harbor_p = sub.add_parser("export-harbor", help="Export a frozen task directory in Harbor format.")
    harbor_p.add_argument("task_dir", type=Path)
    harbor_p.add_argument("destination", type=Path)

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
        verifier = LocalPytestVerifier(python_by_repo=py_map)
    memory = PitfallMemoryStore(args.state / "pitfall-memory")
    return LiveEvalPipeline(
        config=config,
        llm=llm,
        verifier=verifier,
        solvers=_parse_solvers(args.solver),
        memory_store=memory,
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

    return 1


if __name__ == "__main__":
    sys.exit(main())
