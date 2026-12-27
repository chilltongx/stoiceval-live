"""End-to-end Live-PR authoring, dual-track calibration, 4-gate supervision, and blind eval pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import time
from typing import Any

from stoiceval_live.adapters.llm import (
    ReadOnlyWorkspaceProbe,
    StructuredLLMProvider,
    WorkspaceProbeProvider,
)
from stoiceval_live.adapters.solver import SolverAdapter
from stoiceval_live.author.authoring import AuthorHold, author_task
from stoiceval_live.config import EngineConfig
from stoiceval_live.engine.report import render_markdown_report
from stoiceval_live.memory.authoring_dream import AuthoringDreamKB
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.packager import (
    amend_checks,
    materialize_recipe,
    unpack_blind_workspace,
)
from stoiceval_live.runtime.behavior import BehaviorLibrary
from stoiceval_live.runtime.coding_controls import control_patches, run_controls, summarize_controls
from stoiceval_live.runtime.scorer import compute_stratified_score
from stoiceval_live.runtime.verifier import (
    LocalPytestVerifier,
    VerifierBackend,
    resolve_scoped_checks,
)
from stoiceval_live.select.regression import CoverageReverseIndex
from stoiceval_live.select.selector import nominate_from_queue
from stoiceval_live.supervision.gates import (
    arbitrate_trials,
    blind_spec_probe,
    build_review_inputs,
    redteam_mutant,
    review_task,
    validate_review_decision,
)
from stoiceval_live.utils import (
    UTC,
    atomic_write_json,
    atomic_write_text,
    copy_task_tree,
    file_lock,
    freeze_task,
    sha256_file,
    sha256_json,
    task_fingerprint,
)
from stoiceval_live.watch.github import discover_merged_prs, github_rest_get
from stoiceval_live.watch.queue import (
    commit_consumer_offset,
    connect_queue,
    read_queued_window,
    record_task_version,
    scan_repository,
)


class CalibrationFailure(ValueError):
    """Raised when baseline fails to fail or gold reference fails to pass."""

    def __init__(self, message: str, *, record: str | None = None) -> None:
        super().__init__(message)
        self.record = record


def _valid_transitions(evidence: dict[str, Any], checks: list[str], controls: list[str]) -> bool:
    if not checks or not controls:
        return False
    initial = evidence["baseline"]["check_outcomes"]
    final = evidence["gold"]["check_outcomes"]
    if not _matching_cases(evidence["baseline"], evidence["gold"], "f2p"):
        return False
    return all(initial.get(check) == "fail" and final.get(check) == "pass" for check in checks)


def _matching_cases(before: dict, after: dict, track: str) -> bool:
    return before.get("case_digests", {}).get(track) == after.get("case_digests", {}).get(track)


def _materialize_pruned_source(
    source_dir: Path,
    dest_dir: Path,
    *,
    f2p_checks: list[str],
    kept_p2p: list[str],
    pruned_count: int,
) -> Path:
    if dest_dir.exists():
        return dest_dir
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest_dir.parent) as td:
        stage = Path(td) / "task"
        copy_task_tree(source_dir, stage)
        meta = json.loads((stage / "source.json").read_text(encoding="utf-8"))
        meta["f2p_checks"] = list(f2p_checks)
        meta["p2p_checks"] = list(kept_p2p)
        meta["checks"] = list(dict.fromkeys([*f2p_checks, *kept_p2p]))
        meta["p2p_pruned_count"] = pruned_count
        atomic_write_json(stage / "source.json", meta)
        stage.rename(dest_dir)
    return dest_dir


def _trial_artifacts_match(result: dict[str, Any], folder: Path) -> bool:
    try:
        attempt = Path(result["attempt"]).resolve()
        return (
            attempt.parent == folder.resolve()
            and json.loads((attempt / "result.json").read_text(encoding="utf-8")) == result
            and sha256_file(attempt / "candidate.patch") == result["patch_sha256"]
            and sha256_file(attempt / "grade.log") == result["log_sha256"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


class LiveEvalPipeline:
    """Orchestrates live-PR discovery, dual-track calibration, authoring, 4-gate supervision, and eval."""

    def __init__(
        self,
        *,
        config: EngineConfig,
        llm: StructuredLLMProvider,
        verifier: VerifierBackend | None = None,
        probe_provider: WorkspaceProbeProvider | None = None,
        solvers: list[SolverAdapter] | None = None,
        memory_store: PitfallMemoryStore | None = None,
        dream_kb: AuthoringDreamKB | None = None,
        coverage_index: CoverageReverseIndex | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.verifier: VerifierBackend = verifier or LocalPytestVerifier()
        self.probe_provider: WorkspaceProbeProvider = probe_provider or ReadOnlyWorkspaceProbe(
            llm,
            max_files=config.probe_max_files,
            max_file_chars=config.probe_max_file_chars,
            max_greps=config.probe_max_greps,
        )
        self.solvers = list(solvers or [])
        self.memory_store = memory_store
        self.dream_kb = dream_kb or (
            AuthoringDreamKB(Path(config.authoring_kb_dir)) if config.authoring_kb_dir else None
        )
        if coverage_index is not None:
            self.coverage_index: CoverageReverseIndex | None = coverage_index
        elif config.coverage_index_path:
            self.coverage_index = CoverageReverseIndex(Path(config.coverage_index_path))
        else:
            self.coverage_index = None

    def pre_calibrate(
        self, source_dir: Path, work_root: Path, source_key: str
    ) -> dict[str, Any]:
        """Verify F2P and preserve all passing controls; record pre-existing failures."""
        cache_dir = work_root / "pre-calibration" / "v2" / source_dir.name / source_key
        cache_dir.mkdir(parents=True, exist_ok=True)
        passed_file = cache_dir / "passed.json"
        failed_file = cache_dir / "failed.json"

        with file_lock(cache_dir / "lock"):
            if passed_file.is_file():
                cached = json.loads(passed_file.read_text(encoding="utf-8"))
                log_keys = [
                    k
                    for k in ("baseline", "gold", "baseline_p2p", "gold_p2p")
                    if k in cached and isinstance(cached[k], dict)
                ]
                if len(log_keys) == 4 and cached.get("transition_validation") is True and all(
                    (cache_dir / f"{k}.log").is_file()
                    and sha256_file(cache_dir / f"{k}.log") == cached[k].get("log_sha256")
                    for k in log_keys
                ):
                    return cached
            if failed_file.is_file():
                old = json.loads(failed_file.read_text(encoding="utf-8"))
                if (
                    old
                    and isinstance(old.get("baseline"), dict)
                    and isinstance(old.get("gold"), dict)
                    and old["baseline"].get("verdict") in {"fail", "pass"}
                    and old["gold"].get("verdict") in {"fail", "pass"}
                    and not any(
                        old.get(stage, {}).get("verdict") == "infra_error"
                        for stage in ("baseline_p2p", "gold_p2p")
                    )
                ):
                    raise CalibrationFailure(
                        f"baseline={old['baseline']['summary']}; gold={old['gold']['summary']}",
                        record=str(failed_file),
                    )

            meta = json.loads((source_dir / "source.json").read_text(encoding="utf-8"))
            _all, f2p_checks, p2p_checks = resolve_scoped_checks(meta, scope="all")
            f2p_scope = "f2p" if p2p_checks else "all"

            evidence: dict[str, Any] = {
                "baseline": self.verifier.grade(
                    source_dir, None, cache_dir / "baseline.log", scope=f2p_scope
                ).to_dict(),
                "gold": self.verifier.grade(
                    source_dir, source_dir / "reference.patch", cache_dir / "gold.log", scope=f2p_scope
                ).to_dict(),
            }
            evidence["transition_validation"] = _valid_transitions(evidence, f2p_checks, p2p_checks)
            if (
                not evidence["transition_validation"]
                or evidence["baseline"]["verdict"] != "fail"
                or evidence["gold"]["verdict"] != "pass"
            ):
                atomic_write_json(failed_file, evidence)
                if any(
                    evidence[k]["verdict"] == "infra_error" for k in ("baseline", "gold")
                ):
                    raise RuntimeError(f"Calibration environment failure; inspect {failed_file}")
                raise CalibrationFailure(
                    f"baseline={evidence['baseline']['summary']}; gold={evidence['gold']['summary']}",
                    record=str(failed_file),
                )

            if p2p_checks:
                base_p2p = self.verifier.grade(
                    source_dir, None, cache_dir / "baseline_p2p.log", scope="p2p"
                )
                gold_p2p = self.verifier.grade(
                    source_dir, source_dir / "reference.patch", cache_dir / "gold_p2p.log", scope="p2p"
                )
                evidence["baseline_p2p"] = base_p2p.to_dict()
                evidence["gold_p2p"] = gold_p2p.to_dict()

                kept_p2p = [
                    chk
                    for chk in p2p_checks
                    if base_p2p.check_outcomes.get(chk) == "pass"
                    and gold_p2p.check_outcomes.get(chk) == "pass"
                ]
                kept_set = set(kept_p2p)
                pruned_details = [
                    {
                        "check": chk,
                        "baseline": base_p2p.check_outcomes.get(chk, "missing"),
                        "gold": gold_p2p.check_outcomes.get(chk, "missing"),
                    }
                    for chk in p2p_checks
                    if chk not in kept_set
                ]
                evidence["p2p_pruning"] = {
                    "candidates": len(p2p_checks),
                    "kept": len(kept_p2p),
                    "pruned": len(pruned_details),
                    "kept_checks": kept_p2p,
                    "pruned_details": pruned_details,
                }
                if base_p2p.verdict == "infra_error" or gold_p2p.verdict == "infra_error":
                    atomic_write_json(failed_file, evidence)
                    raise RuntimeError(f"P2P environment failure; inspect {failed_file}")
                if not _matching_cases(evidence["baseline_p2p"], evidence["gold_p2p"], "p2p"):
                    atomic_write_json(failed_file, evidence)
                    raise CalibrationFailure("P2P test identities changed", record=str(failed_file))
                if not kept_p2p or any(
                    row["baseline"] != "fail" or row["gold"] != "fail" for row in pruned_details
                ):
                    atomic_write_json(failed_file, evidence)
                    raise CalibrationFailure("P2P coverage lost or unstable", record=str(failed_file))
                if kept_p2p != p2p_checks:
                    pruned_dir = _materialize_pruned_source(
                        source_dir,
                        cache_dir / "pruned-source" / source_dir.name,
                        f2p_checks=f2p_checks,
                        kept_p2p=kept_p2p,
                        pruned_count=len(pruned_details),
                    )
                    evidence["calibrated_source_dir"] = str(pruned_dir)

            atomic_write_json(passed_file, evidence)
            return evidence

    def calibrate_task(
        self, task_dir: Path, version_dir: Path, *, audit_controls: bool = False
    ) -> dict[str, Any]:
        """Check baseline, reference, alternative solutions and negative controls before review."""
        cal_file = version_dir / "calibration.json"
        fail_file = version_dir / "failed-calibration.json"

        meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
        _all, _f2p, p2p_checks = resolve_scoped_checks(meta, scope="all")

        identity_for = getattr(self.verifier, "identity_for", None)
        verifier_id = identity_for(meta["repo"]) if identity_for else self.verifier.identity
        binding = task_fingerprint(task_dir, verifier_salt=verifier_id)
        if not cal_file.exists():
            base_scope = "f2p" if p2p_checks else "all"
            baseline = self.verifier.grade(
                task_dir, None, version_dir / "baseline.log", scope=base_scope
            )
            gold = self.verifier.grade(
                task_dir, task_dir / "reference.patch", version_dir / "gold.log", scope="all"
            )
            gold_passed = bool(compute_stratified_score(gold, meta).strict_resolve)
            evidence: dict[str, Any] = {
                "control_input": binding,
                "verifier_identity": verifier_id,
                "baseline": baseline.to_dict(),
                "gold": gold.to_dict(),
            }
            if p2p_checks:
                evidence["baseline_p2p"] = self.verifier.grade(
                    task_dir, None, version_dir / "baseline_p2p.log", scope="p2p"
                ).to_dict()

            evidence["transition_validation"] = _valid_transitions(
                evidence, _f2p, p2p_checks
            ) and all(
                evidence["baseline_p2p"]["check_outcomes"].get(check) == "pass"
                and evidence["gold"]["check_outcomes"].get(check) == "pass"
                for check in p2p_checks
            )
            p2p_base_bad = "baseline_p2p" in evidence and (
                evidence["baseline_p2p"]["verdict"] != "pass"
                or not _matching_cases(evidence["baseline_p2p"], evidence["gold"], "p2p")
            )

            ready = (
                evidence["baseline"]["verdict"] == "fail"
                and gold_passed
                and not p2p_base_bad
                and evidence["transition_validation"]
            )
            if ready or (audit_controls and gold_passed):
                evidence["controls"] = run_controls(
                    task_dir, version_dir, self.verifier, meta, expected_cases=gold.case_digests
                )
                evidence["control_summary"] = summarize_controls(evidence["controls"])
            if not ready:
                if audit_controls and gold_passed:
                    evidence["diagnostic_only"] = True
                atomic_write_json(fail_file, evidence)
                checked_stages = [evidence["baseline"], evidence["gold"]]
                if "baseline_p2p" in evidence:
                    checked_stages.append(evidence["baseline_p2p"])
                if any(s["verdict"] == "infra_error" for s in checked_stages):
                    raise RuntimeError(f"Calibration environment failure; inspect {fail_file}")
                raise CalibrationFailure(
                    f"baseline={evidence['baseline']['summary']}; gold={evidence['gold']['summary']}",
                    record=str(fail_file),
                )
            library = BehaviorLibrary()
            contract = library.contract(
                meta["repo"],
                (task_dir / "instruction.md").read_text(encoding="utf-8"),
                meta.get("pr") or meta.get("contract_source") or "task instruction",
            )
            base = meta.get("base_commit") or sha256_file(task_dir / "base.tar.gz")
            library.record(
                "Feature",
                contract,
                base=base,
                initial=base,
                final=sha256_file(task_dir / "reference.patch"),
                checks=_f2p,
                outcomes=("fail", "pass"),
                task_id=task_dir.name,
            )
            evidence["behavior"] = library.export()
        else:
            evidence = json.loads(cal_file.read_text(encoding="utf-8"))
            if evidence.get("receipt_id") != sha256_json(
                {k: v for k, v in evidence.items() if k != "receipt_id"}
            ):
                raise ValueError("Coding calibration receipt checksum mismatch")
        controls = evidence.get("controls", {})
        if (
            evidence.get("control_input") != binding
            or evidence.get("transition_validation") is not True
            or set(controls) != {p.stem for p in control_patches(task_dir)}
        ):
            raise ValueError("Stale coding calibration, use a new version directory")
        for name in ("baseline", "gold", "baseline_p2p"):
            if name not in evidence:
                continue
            log_file = version_dir / f"{name}.log"
            if sha256_file(log_file) != evidence[name]["log_sha256"]:
                raise ValueError(f"Calibration log checksum mismatch: {name}")

        for key, row in controls.items():
            if (
                row.get("log_sha256")
                and sha256_file(version_dir / f"{key}.log") != row["log_sha256"]
            ):
                raise ValueError(f"Control log checksum mismatch: {key}")
        errors = evidence["control_summary"]["needs_review"]
        if any(controls[key]["outcome"] == "infra_error" for key in errors):
            atomic_write_json(fail_file, evidence)
            raise RuntimeError(f"Control environment failure; inspect {fail_file}")
        if errors and (
            self.config.strict_mutant
            or any(controls[key]["outcome"] != "survived" for key in errors)
        ):
            atomic_write_json(fail_file, evidence)
            raise CalibrationFailure(
                f"Failed coding controls: {', '.join(errors)}", record=str(fail_file)
            )
        if "mutant" in controls and not cal_file.exists():
            evidence["mutant"] = {
                **controls["mutant"],
                "patch": (task_dir / "mutant.patch").read_text(encoding="utf-8"),
            }
            if (task_dir / "author.json").is_file():
                evidence["mutant"]["counterexample"] = json.loads(
                    (task_dir / "author.json").read_text(encoding="utf-8")
                )["draft"]["counterexample"]
        if errors:
            evidence.setdefault("mutant", {})["advisory_warning"] = True
        if not cal_file.exists():
            evidence["receipt_id"] = sha256_json(evidence)
            atomic_write_json(cal_file, evidence)

        if self.config.enable_redteam and (task_dir / "source.json").is_file():
            rt = redteam_mutant(
                task_dir,
                version_dir / "redteam.json",
                version_dir / "redteam.patch",
                version_dir / "redteam.log",
                llm=self.llm,
                verifier=self.verifier,
                config=self.config,
                expected_cases=evidence["gold"]["case_digests"],
            )
            if rt["verdict"] == "infra_error":
                raise RuntimeError(f"Red-team environment failure; inspect {version_dir / 'redteam.json'}")
            if rt["verdict"] in {"apply_error", "invalid_control"}:
                raise CalibrationFailure(
                    "Red-team control did not produce valid test evidence",
                    record=str(version_dir / "redteam.json"),
                )
            evidence["redteam"] = {
                k: rt[k]
                for k in (
                    "strategy",
                    "description",
                    "verdict",
                    "weak_verifier",
                    "caught_by",
                    "patch_sha256",
                    "log_sha256",
                )
                if k in rt
            }
        return evidence

    def _record_memory_lesson(
        self,
        task_dir: Path,
        *,
        findings: list[str],
        improvements: list[str],
        kind: str,
    ) -> None:
        if not (self.config.enable_pitfall_memory and self.memory_store is not None):
            return
        meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
        fact = self.memory_store.record_lesson(
            repo=str(meta.get("repo", "")),
            source_task_id=str(meta.get("id") or task_dir.name),
            source_pr=meta.get("number"),
            paths=list(meta.get("source_paths") or []) + list(meta.get("test_paths") or []),
            findings=findings,
            improvements=improvements,
            kind=kind,
        )
        if fact is not None and fact.get("hygiene_violations"):
            # Quarantine facts with case-specific path/PR/symbol leaks so they never pollute active retrieval
            self.memory_store.rollback_fact(
                fact["id"],
                reason="auto_quarantined_hygiene_violation",
            )

    def _run_blind_trial(
        self,
        release_dir: Path,
        solver: SolverAdapter,
        attempt_dir: Path,
        expected_cases: dict[str, str],
    ) -> dict[str, Any]:
        attempt_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="stoiceval-blind-work-") as td:
            work = Path(td) / "repo"
            unpack_blind_workspace(release_dir, work)
            attempt = solver.solve(
                workspace=work,
                attempt_dir=attempt_dir,
                timeout_sec=self.config.trial_timeout_sec,
            )
        context = {
            "solver_runtime": attempt.metadata,
            "solver_completed": attempt.exit_code == 0 and not attempt.timed_out and not attempt.error,
            "timeout_sec": self.config.trial_timeout_sec,
            "submitted": False,
        }
        if attempt.error or (attempt.exit_code and not attempt.timed_out):
            return {
                **context, "deadline_delivery": None,
                "model": solver.name,
                "verdict": "infra_error",
                "error": attempt.error,
                "timed_out": attempt.timed_out,
                "seconds": attempt.seconds,
                "attempt": str(attempt_dir),
            }
        if attempt.timed_out:
            return {
                **context, "model": solver.name, "verdict": "fail", "summary": "NO_SUBMISSION",
                "strict_resolve": 0, "deadline_delivery": False, "timed_out": True,
                "solver_seconds": attempt.seconds, "attempt": str(attempt_dir),
            }
        context["submitted"] = attempt.patch_path.is_file() and attempt.patch_path.stat().st_size > 0
        submitted_digest = sha256_file(attempt.patch_path)
        graded = self.verifier.grade(
            release_dir, attempt.patch_path, attempt_dir / "grade.log", scope="all"
        )
        if (graded.case_digests or graded.verdict == "pass") and (
            graded.verdict != "infra_error" and graded.case_digests != expected_cases
        ):
            graded = replace(
                graded, verdict="infra_error",
                summary="NOT_EVALUATED: test identities differ from the calibrated reference",
            )
        release_meta = json.loads((release_dir / "source.json").read_text(encoding="utf-8"))
        strat = compute_stratified_score(graded, release_meta)
        invalid_measurement = graded.verdict == "pass" and not strat.integrity_passed
        verdict = (
            "infra_error"
            if graded.verdict == "infra_error" or invalid_measurement
            else ("pass" if strat.strict_resolve == 1 else "fail")
        )
        if submitted_digest != sha256_file(attempt.patch_path):
            raise ValueError("Candidate changed during grading")
        return {
            **context,
            "deadline_delivery": None if verdict == "infra_error" else verdict == "pass" and context["submitted"],
            "model": solver.name,
            "verdict": verdict,
            "summary": strat.gate_failed if invalid_measurement else graded.summary,
            "case_digests": graded.case_digests,
            "strict_resolve": strat.strict_resolve,
            "gated_fix_rate": strat.gated_fix_rate,
            "raw_fix_rate": strat.raw_fix_rate,
            "soft_score": strat.soft_score,
            "p2p_pass_rate": strat.p2p_pass_rate,
            "f2p_passed": strat.f2p_passed,
            "f2p_failed": max(0, strat.f2p_total - strat.f2p_passed),
            "p2p_passed": strat.p2p_passed,
            "p2p_failed": max(0, strat.p2p_total - strat.p2p_passed),
            "needs_arbitration": strat.needs_arbitration,
            "stratified": strat.to_dict(),
            "timed_out": attempt.timed_out,
            "solver_seconds": attempt.seconds,
            "grade_seconds": graded.seconds,
            "patch_sha256": sha256_file(attempt.patch_path),
            "log_sha256": graded.log_sha256,
            "attempt": str(attempt_dir),
        }

    def process_task(
        self,
        source_dir: Path,
        work_root: Path,
        *,
        prepare_only: bool = False,
        amendments_dir: Path | None = None,
        on_approved: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run the complete pipeline on one materialized task package."""
        if amendments_dir is not None:
            source_dir = amend_checks(source_dir, amendments_dir, work_root / "amended")

        source_repo = json.loads((source_dir / "source.json").read_text(encoding="utf-8"))["repo"]
        identity_for = getattr(self.verifier, "identity_for", None)
        verifier_id = identity_for(source_repo) if identity_for else self.verifier.identity
        source_key = task_fingerprint(source_dir, verifier_salt=verifier_id)
        if self.config.enable_precalibrate:
            pre_ev = self.pre_calibrate(source_dir, work_root, source_key)
            if pre_ev.get("calibrated_source_dir"):
                source_dir = Path(pre_ev["calibrated_source_dir"])
                source_key = task_fingerprint(source_dir, verifier_salt=verifier_id)

        current_source = source_dir
        previous_draft: dict[str, Any] | None = None
        if self.config.enable_authoring:
            current_source = author_task(
                source_dir,
                work_root,
                source_key,
                llm=self.llm,
                config=self.config,
                memory_store=self.memory_store,
                dream_kb=self.dream_kb,
            )
            if (current_source / "author.json").is_file():
                previous_draft = json.loads(
                    (current_source / "author.json").read_text(encoding="utf-8")
                ).get("draft")

        for rework_round in range(self.config.max_author_reworks + 1):
            ident = task_fingerprint(current_source, verifier_salt=verifier_id)
            version_dir = work_root / "tasks" / current_source.name / ident
            version_dir.mkdir(parents=True, exist_ok=True)

            with file_lock(version_dir / "lock"):
                task_dir = freeze_task(current_source, version_dir / "original")
                task_ident = task_fingerprint(task_dir, verifier_salt=verifier_id)
                if task_ident != ident:
                    raise ValueError("Frozen task checksum mismatch")

                evidence = self.calibrate_task(task_dir, version_dir)

                accepted = False
                last_decision: dict[str, Any] = {}
                last_record_path: Path | None = None
                for rev in range(self.config.max_review_revisions):
                    folder = version_dir / f"review-{rev}"
                    folder.mkdir(exist_ok=True)
                    rec_path = folder / "decision.json"
                    review_evidence = dict(evidence)
                    if self.config.enable_blind_probe:
                        probe = blind_spec_probe(
                            task_dir,
                            folder / "blind-probe.json",
                            probe_provider=self.probe_provider,
                            config=self.config,
                        )
                        review_evidence["blind_probe"] = {
                            k: probe[k]
                            for k in (
                                "entry_points",
                                "expected_behaviors",
                                "contract_ambiguities",
                                "localization_effort",
                                "confidence",
                            )
                        }
                    decision = review_task(
                        task_dir,
                        review_evidence,
                        rec_path,
                        llm=self.llm,
                        config=self.config,
                    )
                    _, expected_hashes = build_review_inputs(task_dir, review_evidence)
                    if decision.get("inputs_sha256") != expected_hashes:
                        raise ValueError("Review input checksum mismatch")
                    task_meta = json.loads((task_dir / "source.json").read_text(encoding="utf-8"))
                    validate_review_decision(
                        {
                            k: decision[k]
                            for k in ("decision", "findings", "improvements", "revised_instruction")
                        },
                        review_evidence,
                        reference_patch=(task_dir / "reference.patch").read_text(encoding="utf-8"),
                        task_mode=str(task_meta.get("task_mode") or "feature_contract"),
                        source_paths=list(task_meta.get("source_paths") or []),
                        tests_patch=(task_dir / "tests.patch").read_text(encoding="utf-8"),
                        runner=str(task_meta.get("runner") or "pytest"),
                        enable_anti_overhinting=self.config.enable_anti_overhinting,
                    )
                    last_decision = decision
                    last_record_path = rec_path
                    if decision["decision"] == "accept":
                        accepted = True
                        break
                    replacement = decision.get("revised_instruction")
                    if (
                        decision["decision"] == "revise"
                        and isinstance(replacement, str)
                        and replacement.strip()
                        and rev + 1 < self.config.max_review_revisions
                    ):
                        task_dir = freeze_task(
                            task_dir,
                            folder / "revision",
                            overrides={"instruction.md": replacement.rstrip() + "\n"},
                        )
                        task_ident = task_fingerprint(
                            task_dir, verifier_salt=verifier_id
                        )
                        continue
                    break

                if not accepted:
                    self._record_memory_lesson(
                        task_dir,
                        findings=list(last_decision.get("findings") or []),
                        improvements=list(last_decision.get("improvements") or []),
                        kind=f"review_{last_decision.get('decision', 'reject')}",
                    )
                    can_rework = (
                        self.config.enable_authoring
                        and last_decision.get("decision") == "revise"
                        and rework_round < self.config.max_author_reworks
                    )
                    if can_rework:
                        current_source = author_task(
                            source_dir,
                            work_root,
                            source_key,
                            llm=self.llm,
                            config=self.config,
                            memory_store=self.memory_store,
                            dream_kb=self.dream_kb,
                            review_feedback={
                                "round": rework_round + 1,
                                "findings": last_decision.get("findings", []),
                                "improvements": last_decision.get("improvements", []),
                                "redteam": evidence.get("redteam"),
                            },
                            previous_draft=previous_draft,
                        )
                        if (current_source / "author.json").is_file():
                            previous_draft = json.loads(
                                (current_source / "author.json").read_text(encoding="utf-8")
                            ).get("draft")
                        continue
                    return {
                        "id": source_dir.name,
                        "repo": json.loads((task_dir / "source.json").read_text(encoding="utf-8")).get("repo"),
                        "status": last_decision.get("decision", "reject"),
                        "record": str(last_record_path) if last_record_path else None,
                    }

                release_dir = freeze_task(task_dir, version_dir / "release")
                release_id = task_fingerprint(release_dir, verifier_salt=verifier_id)
                if release_id != task_ident:
                    raise ValueError("Frozen release fingerprint mismatch")

                release_meta = json.loads((release_dir / "source.json").read_text(encoding="utf-8"))
                repo_name = release_meta["repo"]
                approved_record = {
                    "id": source_dir.name,
                    "repo": repo_name,
                    "runner": release_meta.get("runner", "pytest"),
                    "task_mode": release_meta.get("task_mode", "feature_contract"),
                    "status": "approved",
                    "version": release_id,
                    "release": str(release_dir),
                    "review": str(last_record_path),
                    "control_summary": evidence["control_summary"],
                    "score_eligible": not evidence["control_summary"]["needs_review"],
                }
                if prepare_only or not self.solvers:
                    if on_approved is not None:
                        on_approved(approved_record)
                    return approved_record

                scores: dict[str, dict[str, Any]] = {}
                for solver in self.solvers:
                    solver_dir = version_dir / "trials" / solver.name
                    solver_dir.mkdir(parents=True, exist_ok=True)
                    res_path = solver_dir / "result.json"
                    solver_id = getattr(solver, "identity", None)
                    cache_id = sha256_json({
                        "release": release_id, "solver": solver_id,
                        "timeout": self.config.trial_timeout_sec, "verifier": verifier_id,
                        "test_cases": evidence["gold"]["case_digests"],
                    })
                    if res_path.is_file():
                        cached = json.loads(res_path.read_text(encoding="utf-8"))
                        if (solver_id and cached.get("cache_id") == cache_id
                                and cached.get("release") == release_id and not cached.get("timed_out")
                                and cached.get("verdict") in {"pass", "fail"}
                                and _trial_artifacts_match(cached, solver_dir)):
                            scores[solver.name] = cached
                            continue
                    attempt_dir = Path(tempfile.mkdtemp(prefix="attempt-", dir=solver_dir))
                    trial_res = self._run_blind_trial(
                        release_dir, solver, attempt_dir, evidence["gold"]["case_digests"]
                    )
                    trial_res.update(release=release_id, cache_id=cache_id, verifier_identity=verifier_id)
                    atomic_write_json(attempt_dir / "result.json", trial_res)
                    atomic_write_json(res_path, trial_res)
                    scores[solver.name] = trial_res

                all_graded = all(r.get("verdict") in {"pass", "fail"} for r in scores.values())
                complete = all_graded and all(not r["timed_out"] for r in scores.values())
                out: dict[str, Any] = {
                    "id": source_dir.name,
                    "repo": repo_name,
                    "runner": release_meta.get("runner", "pytest"),
                    "task_mode": release_meta.get("task_mode", "feature_contract"),
                    "status": "evaluated" if all_graded else "infra_error",
                    "version": release_id,
                    "release": str(release_dir),
                    "review": str(last_record_path),
                    "models": scores,
                    "control_summary": evidence["control_summary"],
                    "score_eligible": complete and approved_record["score_eligible"],
                }

                if complete and self.config.enable_arbitrator:
                    arb_path = version_dir / "arbitration.json"
                    arb = arbitrate_trials(
                        release_dir,
                        scores,
                        arb_path,
                        llm=self.llm,
                        config=self.config,
                    )
                    if arb.get("classification") not in (None, "NONE"):
                        out["arbitration"] = arb
                        out["score_eligible"] = out["score_eligible"] and bool(arb["score_eligible"])
                        out["score_audit_classification"] = arb["classification"]
                        out["score_audit_record"] = str(arb.get("record_path") or arb_path)
                        out["score_audit_evidence"] = arb["evidence"]
                        if not arb["score_eligible"]:
                            self._record_memory_lesson(
                                release_dir,
                                findings=list(arb.get("evidence") or []),
                                improvements=[f"Arbitrator flagged {arb['classification']}"],
                                kind=f"arbitration_{arb['classification'].lower()}",
                            )
                            # Closed-loop Gate-4b rework: route JUDGE_BUG / SPEC_AMBIGUITY back to Author
                            if (
                                arb.get("classification") in {"JUDGE_BUG", "SPEC_AMBIGUITY"}
                                and self.config.enable_authoring
                                and rework_round < self.config.max_author_reworks
                            ):
                                current_source = author_task(
                                    source_dir,
                                    work_root,
                                    source_key,
                                    llm=self.llm,
                                    config=self.config,
                                    memory_store=self.memory_store,
                                    dream_kb=self.dream_kb,
                                    review_feedback={
                                        "round": rework_round + 1,
                                        "source": "post_trial_arbitration",
                                        "classification": arb["classification"],
                                        "recommended_action": arb.get("recommended_action"),
                                        "findings": list(arb.get("evidence") or []),
                                        "improvements": [
                                            f"Resolve post-trial {arb['classification']} ({arb.get('recommended_action')})"
                                        ],
                                    },
                                    previous_draft=previous_draft,
                                )
                                if (current_source / "author.json").is_file():
                                    previous_draft = json.loads(
                                        (current_source / "author.json").read_text(encoding="utf-8")
                                    ).get("draft")
                                continue

                if on_approved is not None and out["score_eligible"]:
                    on_approved(approved_record)
                return out

        raise AuthorHold("Exhausted maximum rework attempts")

    def run_cycle(
        self,
        *,
        state_dir: Path,
        out_dir: Path,
        repos: list[str],
        per_repo: int = 1,
        bootstrap_days: int = 15,
        prepare_only: bool = False,
        fetch_fn: Callable[[str, datetime, datetime], list[dict[str, Any]]] = discover_merged_prs,
        api_fn: Callable[[str], Any] = github_rest_get,
    ) -> dict[str, Any]:
        """Scan repositories, nominate PRs, materialize packages, and run the full pipeline."""
        out_dir.mkdir(parents=True, exist_ok=True)
        db = connect_queue(state_dir)
        cov_index = self.coverage_index
        if cov_index is None:
            default_cov_db = state_dir / "coverage-index.sqlite3"
            if default_cov_db.is_file():
                cov_index = CoverageReverseIndex(default_cov_db)

        now = datetime.now(UTC).replace(microsecond=0)
        since = now - timedelta(days=bootstrap_days)
        consumer = str(out_dir.resolve())
        results: list[dict[str, Any]] = []
        try:
            for repo in repos:
                norm_repo = repo.strip().lower()
                scan_repository(
                    db,
                    norm_repo,
                    now,
                    fetch=fetch_fn,
                    bootstrap_days=bootstrap_days,
                )
                window = read_queued_window(db, norm_repo, consumer, since, limit=20)
                if window is None:
                    continue
                recipes, _trace = nominate_from_queue(
                    db,
                    window,
                    config=self.config,
                    per_repo=per_repo,
                    api_fn=api_fn,
                )
                for recipe in recipes:
                    try:
                        pkg = materialize_recipe(
                            recipe,
                            out_dir / "packages",
                            config=self.config,
                            db=db,
                            window=window,
                            coverage_index=cov_index,
                            api_fn=api_fn,
                        )
                        res = self.process_task(pkg, out_dir, prepare_only=prepare_only)
                    except (AuthorHold, CalibrationFailure) as exc:
                        res = {
                            "id": recipe["id"],
                            "repo": norm_repo,
                            "status": "rejected_gate",
                            "error": str(exc),
                        }
                        if isinstance(exc, CalibrationFailure) and exc.record:
                            res["record"] = exc.record
                    except Exception as exc:
                        res = {
                            "id": recipe["id"],
                            "repo": norm_repo,
                            "status": "infra_error",
                            "error": str(exc),
                        }
                    results.append(res)
                    record_task_version(
                        db,
                        norm_repo,
                        int(recipe["number"]),
                        str(res.get("version") or "unfrozen"),
                        recipe["id"],
                        str(res.get("status") or "unknown"),
                        res,
                    )
                commit_consumer_offset(db, consumer, norm_repo, window["new_rows"][norm_repo][1])
        finally:
            db.close()

        report = {
            "generated_at": now.isoformat().replace("+00:00", "Z"),
            "models": [s.name for s in self.solvers],
            "tasks": results,
        }
        atomic_write_json(out_dir / "index.json", report)
        atomic_write_text(out_dir / "REPORT.md", render_markdown_report(report, out_dir))
        return report

    def follow_forever(
        self,
        *,
        state_dir: Path,
        out_dir: Path,
        repos: list[str],
        interval_sec: int = 900,
        per_repo: int = 2,
        bootstrap_days: int = 15,
        prepare_only: bool = False,
        max_rounds: int | None = None,
    ) -> None:
        """Continuous daemon loop polling repositories and processing newly merged PRs."""
        rounds = 0
        while max_rounds is None or rounds < max_rounds:
            self.run_cycle(
                state_dir=state_dir,
                out_dir=out_dir,
                repos=repos,
                per_repo=per_repo,
                bootstrap_days=bootstrap_days,
                prepare_only=prepare_only,
            )
            rounds += 1
            if max_rounds is not None and rounds >= max_rounds:
                break
            time.sleep(max(1, interval_sec))
