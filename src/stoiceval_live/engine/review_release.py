"""Evidence receipts and immutable, content-addressed review releases."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any

from stoiceval_live.runtime.behavior import BehaviorLibrary
from stoiceval_live.runtime.review_grader import ReviewVerdict, verify_review_poc
from stoiceval_live.runtime.review_meta import review_controls
from stoiceval_live.utils import atomic_write_json, parse_instant, sha256_file, sha256_json

EXECUTION_FILES = ("blind/base.tar.gz", "blind/pr.patch")
PACKAGE_FILES = (*EXECUTION_FILES, "blind/PR_CONTEXT.md", "ground_truth.json")
REPAIR_FILES = ("post_review.patch", "fixed.patch")
RELEASE_SCHEMA = "stoiceval.review.v5"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_draft(root: Path) -> None:
    path = root / "manifest.json"
    if path.is_file() and _read(path).get("state") == "FROZEN":
        raise ValueError("Do not modify a frozen release; use a new draft directory")


def _rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in report.get("tasks", []):
        tid = row["task_id"]
        if not tid or Path(tid).name != tid or tid in (".", "..") or tid in rows:
            raise ValueError(f"Invalid or duplicate task id: {tid}")
        rows[tid] = row
    return rows


def _package(root: Path, row: dict[str, Any]) -> Path:
    path = Path(row.get("package_dir") or root / row["task_id"])
    return path if path.is_dir() else root / path.name


def execution_digest(package: Path) -> str:
    return sha256_json({name: sha256_file(package / name) for name in EXECUTION_FILES})


def package_digest(package: Path) -> str:
    names = (*PACKAGE_FILES, *(name for name in REPAIR_FILES if (package / name).is_file()))
    return sha256_json({name: sha256_file(package / name) for name in names})


def _visible_source(package: Path, source: Any, excerpt: Any) -> bool:
    """Match a curator's citation to the blind snapshot, not to later review comments."""
    if not isinstance(source, str) or not isinstance(excerpt, str) or not excerpt.strip():
        return False
    path, _, line = source.rpartition(":")
    if (
        not path
        or not line.isdecimal()
        or int(line) < 1
        or Path(path).is_absolute()
        or ".." in Path(path).parts
    ):
        return False
    if path == "PR_CONTEXT.md":
        content = (package / "blind" / path).read_bytes()
    else:
        with tarfile.open(package / "blind/base.tar.gz", "r:gz") as archive:
            member = next(
                (entry for entry in archive if entry.name == path and entry.isfile()), None
            )
            if member is None:
                return False
            stream = archive.extractfile(member)
            if stream is None:
                return False
            with stream:
                content = stream.read()
    lines = content.decode("utf-8", "replace").splitlines()
    cited = excerpt.splitlines()
    start = int(line) - 1
    return [text.strip() for text in lines[start : start + len(cited)]] == [
        text.strip() for text in cited
    ]


def calibrate_witnesses(packages: Path, witnesses: Path, timeout_sec: int = 180) -> dict[str, Any]:
    """Run curator-supplied witnesses, never arbitrary commands from the release manifest."""
    entries = _rows(_read(packages / "manifest.json"))
    results = []
    for tid, witness in _rows(_read(witnesses)).items():
        entry = entries[tid]
        package = _package(packages, entry)
        gt = _read(package / "ground_truth.json")
        if entry["status"] != "ok" or gt["task_id"] != tid or gt["label"] == "merge_ready":
            raise ValueError(f"Not a packaged blocking candidate: {tid}")
        if not all(
            str(witness.get(key) or "").strip() for key in ("contract", "source", "defect_id")
        ):
            raise ValueError(f"{tid}: contract, source and defect_id are required")
        verdict = ReviewVerdict.from_dict({**witness, "decision": "request_changes"})
        if gt.get("repair_support") and (
            not witness.get("reviewed_repair_sha256")
            or witness["reviewed_repair_sha256"] != (gt.get("repair") or {}).get("sha256")
        ):
            results.append(
                {"task_id": tid, "status": "needs_review", "reason": "support_not_reviewed"}
            )
            continue
        if not _visible_source(package, witness["source"], witness.get("source_excerpt")):
            results.append(
                {"task_id": tid, "status": "needs_review", "reason": "unverified_contract_source"}
            )
            continue
        detail = verify_review_poc(package, verdict, gt, timeout_sec=timeout_sec)
        verified = detail.get("causal_verified") and any(
            anchor.get("blocking") is True and anchor.get("addressed_by_code") is True
            for anchor in gt.get("anchors", [])
        )
        repeat = (
            verify_review_poc(package, verdict, gt, timeout_sec=timeout_sec) if verified else {}
        )
        verified = bool(
            verified
            and repeat.get("causal_verified")
            and repeat["fixed_sha256"] == detail["fixed_sha256"]
        )
        library = BehaviorLibrary()
        if verified:
            contract = library.contract(gt["repo"], witness["contract"], witness["source"])
            base = gt["effective_base_sha"]
            proposed = sha256_file(package / "blind/pr.patch")
            checks = [sha256_json([verdict.poc_patch, verdict.poc_test_cmd])]
            defect = library.record(
                "Defect",
                contract,
                base=base,
                initial=base,
                final=proposed,
                checks=checks,
                outcomes=("pass", "fail"),
                task_id=tid,
            )
            library.record(
                "Fix",
                contract,
                base=base,
                initial=proposed,
                final=detail["fixed_sha256"],
                checks=checks,
                outcomes=("fail", "pass"),
                task_id=tid,
                defect=defect,
            )
        results.append(
            {
                "task_id": tid,
                "package_digest": package_digest(package),
                "status": "verified" if verified else "needs_review",
                "repeat_verified": verified,
                "reviewed_repair_sha256": witness.get("reviewed_repair_sha256"),
                "defect_id": witness["defect_id"],
                "contract": witness["contract"],
                "source": witness["source"],
                "source_excerpt": witness["source_excerpt"],
                "severity": "blocker",
                "poc_detail": detail,
                "behavior": library.export(),
                "witness": {"poc_patch": verdict.poc_patch, "poc_test_cmd": verdict.poc_test_cmd},
            }
        )
    return {"tasks": results}


def _admit(
    package: Path,
    entry: dict[str, Any],
    supervision: dict[str, Any],
    probe: dict[str, Any],
    evidence: dict[str, Any],
) -> tuple[str, str]:
    gt = _read(package / "ground_truth.json")
    tid = entry["task_id"]
    if gt.get("task_id") != tid or gt.get("label") != entry.get("label"):
        return "REJECTED", "manifest_mismatch"
    parse_instant(gt["snapshot_ts"])
    if (gt.get("scm_compat_version") or {}).get("origin") == "unverified_fallback":
        return "NEEDS_REVIEW", "unknown_scm_version"
    if gt.get("context_policy") not in {
        "as_of_snapshot",
        "withheld_late_edit",
        "withheld_unknown_time",
    }:
        return "NEEDS_REVIEW", "missing_temporal_check"
    smoke_path = package / "env_smoke.json"
    smoke = _read(smoke_path) if smoke_path.exists() else {}
    if (
        smoke.get("status") != "ok"
        or not smoke.get("executed")
        or not smoke.get("checks_digest")
        or smoke.get("task_id") != tid
        or smoke.get("execution_digest") != execution_digest(package)
    ):
        return "INFRA_ERROR", "missing_failed_or_stale_smoke"
    digest = package_digest(package)
    if (
        supervision.get("status") != "ok"
        or supervision.get("decision") != "accept"
        or supervision.get("package_digest") != digest
    ):
        return "NEEDS_REVIEW", "missing_rejected_or_stale_supervision"
    if probe.get("status") == "quarantined":
        return "QUARANTINED", "probe_found_regression"
    if probe.get("status") == "error":
        return "INFRA_ERROR", "probe_error"
    if probe.get("status") == "needs_review" or probe.get("poc_outcome") in {
        "persists_after_fix", "refuted_by_fix"
    }:
        return "NEEDS_REVIEW", "unresolved_probe"
    if gt["label"] == "merge_ready":
        if probe.get("status") != "clean_after_probe" or probe.get("package_digest") != digest:
            return "NEEDS_REVIEW", "missing_or_stale_clean_probe"
    else:
        detail = evidence.get("poc_detail") or {}
        repair = gt.get("repair") or {}
        if repair.get("kind") != "same_base_projection_v2" or not repair.get("source_base_sha"):
            return "NEEDS_REVIEW", "unverified_repair_origin"
        if gt.get("repair_support") and evidence.get("reviewed_repair_sha256") != repair["sha256"]:
            return "NEEDS_REVIEW", "support_not_reviewed"
        if not _visible_source(package, evidence.get("source"), evidence.get("source_excerpt")):
            return "NEEDS_REVIEW", "unverified_contract_source"
        contracts = list(evidence.get("behavior", {}).get("contracts", {}).values())
        if contracts != [
            {
                "repo": gt["repo"].strip().lower(),
                "statement": evidence.get("contract"),
                "source": evidence.get("source"),
            }
        ]:
            return "NEEDS_REVIEW", "unbound_contract"
        if (
            evidence.get("status") != "verified"
            or evidence.get("package_digest") != digest
            or detail.get("causal_verified") is not True
            or not detail.get("fixed_sha256")
            or detail["fixed_sha256"] != repair.get("sha256")
        ):
            return "NEEDS_REVIEW", "missing_or_stale_witness"
    return "FROZEN", "gold"


def freeze_review(
    packages: Path,
    supervision_path: Path,
    probe_path: Path,
    destination: Path,
    evidence_path: Path | None = None,
    *,
    since: str | None = None,
) -> dict[str, Any]:
    """Copy only independently admitted snapshots. Never promote a mate by association."""
    if destination.exists():
        raise FileExistsError(destination)
    cutoff = parse_instant(since) if since else None
    source = _read(packages / "manifest.json")
    supervision = _read(supervision_path)
    probe = _read(probe_path)
    reviewed, probed = _rows(supervision), _rows(probe)
    evidence = _rows(_read(evidence_path)) if evidence_path else {}
    approved = set(supervision["approved_task_ids"]) & set(probe["approved_task_ids"])
    accepted, rejected = {}, []
    library = BehaviorLibrary()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "release"
        stage.mkdir()
        for tid, entry in _rows(source).items():
            if entry.get("status") != "ok":
                rejected.append({"task_id": tid, "state": "REJECTED", "reason": "pack_failed"})
                continue
            package = _package(packages, entry)
            review, check, witness = (
                reviewed.get(tid, {}),
                probed.get(tid, {}),
                evidence.get(tid, {}),
            )
            try:
                state, reason = _admit(package, entry, review, check, witness)
                if cutoff:
                    gt = _read(package / "ground_truth.json")
                    snapshot = parse_instant(gt.get("context_cutoff_ts") or gt["snapshot_ts"])
                    if snapshot <= cutoff:
                        state, reason = "REJECTED", "outside_time_holdout"
            except (OSError, ValueError, KeyError) as exc:
                state, reason = "NEEDS_REVIEW", str(exc)
            if state == "FROZEN" and tid not in approved:
                state, reason = "NEEDS_REVIEW", "not_explicitly_approved"
            if state != "FROZEN":
                rejected.append({"task_id": tid, "state": state, "reason": reason})
                continue
            meta = review_controls(_read(package / "ground_truth.json"), witness)
            if not meta["passed"]:
                rejected.append(
                    {
                        "task_id": tid,
                        "state": "NEEDS_REVIEW",
                        "reason": "failed_meta_eval",
                        "meta": meta,
                    }
                )
                continue
            target = stage / tid
            (target / "blind").mkdir(parents=True)
            for name in (*PACKAGE_FILES, *REPAIR_FILES, "env_smoke.json"):
                if (package / name).is_file():
                    shutil.copyfile(package / name, target / name)
            digest = package_digest(target)
            if digest != review["package_digest"]:
                raise ValueError(f"{tid} changed during freeze")
            receipt = {
                "review": review,
                "probe": check,
                "defect": witness,
                "meta_evaluation": meta,
                "smoke": _read(target / "env_smoke.json"),
            }
            atomic_write_json(target / "evidence.json", receipt)
            accepted[tid] = {
                **entry,
                "package_dir": tid,
                "state": "FROZEN",
                "quality": "gold",
                "package_digest": digest,
                "evidence_digest": sha256_json(receipt),
            }
        pairs = []
        paired = set()
        drifted = set()
        for pair in source.get("pairs", []):
            before, after = pair["before_task_id"], pair["after_task_id"]
            if before not in accepted or after not in accepted:
                continue
            original, control = stage / before, stage / after
            if (
                before in paired
                or after in paired
                or before == after
                or accepted[before]["label"] == "merge_ready"
                or accepted[after]["label"] != "merge_ready"
                or not (original / "fixed.patch").is_file()
                or sha256_file(original / "fixed.patch") != sha256_file(control / "blind/pr.patch")
                or sha256_file(original / "blind/base.tar.gz")
                != sha256_file(control / "blind/base.tar.gz")
                or sha256_file(original / "blind/PR_CONTEXT.md")
                != sha256_file(control / "blind/PR_CONTEXT.md")
                or _read(control / "ground_truth.json").get("pair_origin_task_id") != before
            ):
                raise ValueError(f"Invalid counterfactual pair: {before}, {after}")
            if (
                _read(original / "env_smoke.json")["checks_digest"]
                != _read(control / "env_smoke.json")["checks_digest"]
            ):
                drifted.update((before, after))
                continue
            pairs.append(pair)
            paired.update((before, after))
        for tid, entry in list(accepted.items()):
            gt = _read(stage / tid / "ground_truth.json")
            if tid not in paired and (
                entry["label"] != "merge_ready" or gt.get("pair_role") == "after_fix"
            ):
                rejected.append(
                    {
                        "task_id": tid,
                        "state": "NEEDS_REVIEW",
                        "reason": "different_smoke_controls"
                        if tid in drifted
                        else "missing_approved_mate",
                    }
                )
                del accepted[tid]
                shutil.rmtree(stage / tid)
            elif entry["label"] != "merge_ready":
                library.include(evidence[tid]["behavior"])
        atomic_write_json(stage / "behaviors.json", library.export())
        manifest = {
            "schema": RELEASE_SCHEMA,
            "state": "FROZEN",
            "since": since,
            "tasks": list(accepted.values()),
            "excluded": rejected,
            "pairs": pairs,
            "total": len(accepted),
            "behavior_digest": sha256_json(library.export()),
        }
        manifest["release_id"] = sha256_json(manifest)
        atomic_write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    return manifest


def select_review_tasks(
    root: Path,
    approved_from: Path | None = None,
    task_ids: list[str] | None = None,
    require_pairs: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], str | None]:
    manifest = _read(root / "manifest.json")
    release = manifest.get("release_id")
    if release or manifest.get("schema") == RELEASE_SCHEMA:
        if (
            not release
            or manifest.get("state") != "FROZEN"
            or manifest.get("schema") != RELEASE_SCHEMA
            or sha256_json(_read(root / "behaviors.json")) != manifest.get("behavior_digest")
            or release
            != sha256_json({key: val for key, val in manifest.items() if key != "release_id"})
        ):
            raise ValueError("Frozen manifest digest mismatch")
    wanted = set(task_ids) if task_ids else None
    if approved_from:
        approval = _read(approved_from)
        allowed = set(approval["approved_task_ids"])
        for tid, row in _rows(approval).items():
            if row.get("status") in {"quarantined", "error", "needs_review", "failed"}:
                allowed.discard(tid)
            if row.get("poc_outcome") in {
                "env_error",
                "timeout",
                "control_error",
                "patch_apply_failed",
                "persists_after_fix",
                "refuted_by_fix",
            }:
                allowed.discard(tid)
        allowed.difference_update(row["task_id"] for row in approval.get("quarantined", []))
        wanted = allowed if wanted is None else wanted & allowed
    selected = {}
    for tid, entry in _rows(manifest).items():
        if entry.get("status") != "ok" or (wanted is not None and tid not in wanted):
            continue
        package = root / tid if release else _package(root, entry)
        if release:
            if (
                entry.get("state") != "FROZEN"
                or package_digest(package) != entry["package_digest"]
                or sha256_json(_read(package / "evidence.json")) != entry["evidence_digest"]
            ):
                raise ValueError(f"Frozen package digest mismatch: {tid}")
        selected[tid] = {**entry, "package_dir": str(package.resolve())}
    pairs = [
        pair
        for pair in manifest.get("pairs", [])
        if pair["before_task_id"] in selected and pair["after_task_id"] in selected
    ]
    if require_pairs:
        if not pairs:
            raise ValueError("--require-pairs needs an approved before/after pair after filtering")
        paired = {pair[key] for pair in pairs for key in ("before_task_id", "after_task_id")}
        selected = {tid: row for tid, row in selected.items() if tid in paired}
    return list(selected.values()), pairs, release
