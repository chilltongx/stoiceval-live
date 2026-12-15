"""Reproduce a reported regression from a frozen package and a separate curator test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any
import uuid

from stoiceval_live.runtime import replay_guest
from stoiceval_live.runtime.maintainer_layout import package_digest
from stoiceval_live.runtime.regression_evidence import (
    PROTOCOL,
    blind_case,
    replay_groups,
    seal_replay,
    selected_finding,
    validate_replay,
    validate_spec,
)
from stoiceval_live.utils import sha256_json


def archive_digest(folder: Path) -> str:
    """Bytewise Clean-15 worker fingerprint. Historical runs use a different file order."""
    paths = [folder / name for name in ("instruction.md", "task.json", "base.tar.gz")]
    for subdir in ("prs", "hidden"):
        paths.extend(
            sorted(
                path
                for path in (folder / subdir).rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
        )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                digest.update(chunk)
    return digest.hexdigest()


def verify_contract(folder: Path, spec: dict[str, Any], pid: str) -> None:
    validate_spec(spec)
    source = spec["source"]
    if source in {"instruction.md", f"prs/{pid}.md"}:
        body = (folder / source).read_text(encoding="utf-8")
    elif source.startswith("base/") and ".." not in Path(source).parts:
        with tarfile.open(folder / "base.tar.gz") as archive:
            rel = source[5:]
            matches = [m for m in archive if m.name.removeprefix("./") == rel]
            if not rel or len(matches) != 1:
                raise ValueError("Missing or ambiguous public source")
            member = matches[0]
            if not member.isfile() or member.size > 2_000_000:
                raise ValueError("Invalid public source")
            body = archive.extractfile(member).read().decode("utf-8")
    else:
        raise ValueError("Contract must cite a public frozen source")
    lines = body.splitlines()
    if spec["line"] > len(lines) or spec["quote"] not in lines[spec["line"] - 1]:
        raise ValueError("Public contract citation does not match the snapshot")


def _plans(truth: dict[str, Any]) -> list[list[str]]:
    return truth.get("optimal_plans") or [
        sorted(
            key
            for key, item in truth["prs"].items()
            if item.get("expected_action") == "merge"
            or (item.get("expected_action") is None and item.get("category") == "A_merge")
        )
    ]


def audit_archived_replay(
    folder: Path,
    run: dict[str, Any],
    receipt: dict[str, Any],
) -> dict[str, Any]:
    """Read-only historical QA. Never turn a replay into a semantic grade."""
    truth = json.loads((folder / "hidden/ground_truth.json").read_text(encoding="utf-8"))
    tid = run["task_id"]
    pid = receipt["pr_id"]
    workspace = run["workspace"]
    grade = run["grade"]
    if (
        truth["task_id"] != tid
        or workspace["task"] != tid
        or grade["task_id"] != tid
        or workspace["digest"] != archive_digest(folder)
        or pid not in truth["prs"]
        or grade["predicted_actions"].get(pid) != "reject"
        or run.get("pilot")
    ):
        raise ValueError("Archived case mismatch")
    plans = _plans(truth)
    plan = {
        "plan_id": sha256_json(run),
        "models": [run["model"]],
        "tasks": {tid: {"package_digest": package_digest(folder), "optimal_plans": plans}},
    }
    key, case = blind_case(plan, run, pid, receipt.get("finding_index"))
    verify_contract(folder, receipt["spec"], pid)
    validate_replay(receipt, plan, {key: case}, {tid: workspace["image_id"]}, scope="archived_qa")
    outcome = receipt["outcome"]
    affected = bool(outcome.get("affected_plans"))
    only_delivery = all(group == [pid] for group in plans)
    return {
        "task_id": tid,
        "pr_id": pid,
        "case_id": key,
        "replay_id": receipt["replay_id"],
        "observation": outcome,
        "qualifies_for_review": receipt["qualifies_for_review"],
        "review": "pending_independent_review",
        "verified_discovery": None,
        "action": (
            "retire_or_replace_sole_delivery"
            if affected and only_delivery
            else "rebuild_and_regrade_all_or_retire"
            if affected
            else "assess_claim_against_contract"
        ),
        "raw_score": grade["maintainer_score"],
        "official_score": None,
        "score_eligible": False,
    }


def _docker(inputs: Path, image: str) -> dict[str, Any]:
    inputs.chmod(0o755)
    for path in inputs.iterdir():
        path.chmod(0o444)
    name = f"stoiceval-replay-{uuid.uuid4().hex}"
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=2g",
        "--cpus=2",
        "--pids-limit=128",
        "--tmpfs=/tmp:rw,nosuid,size=1g",
        "--workdir=/tmp",
        "--mount",
        f"type=bind,src={inputs},dst=/inputs,readonly",
        "--entrypoint=python3",
        image,
        "-I",
        "-B",
        "/inputs/replay_guest.py",
    ]
    try:
        process = subprocess.run(command, capture_output=True, timeout=180, check=True)
        result = json.loads(process.stdout)
        return result if isinstance(result, dict) else {"error": "invalid_output"}
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
        return {"error": "timeout"}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"error": type(error).__name__}


def _observe(
    folder: Path,
    meta: dict[str, Any],
    patches: list[tuple[bytes, list[str]]],
    witness: bytes,
    marker: str,
    image: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="maintainer-replay-") as scratch:
        inputs = Path(scratch) / "inputs"
        inputs.mkdir()
        shutil.copyfile(folder / "base.tar.gz", inputs / "base.tar.gz")
        shutil.copyfile(replay_guest.__file__, inputs / "replay_guest.py")
        (inputs / "witness.py").write_bytes(witness)
        config = {
            "marker": marker,
            "roots": meta.get("python_roots") or ["."],
            "patches": [filters for _, filters in patches],
        }
        (inputs / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for index, (patch, _) in enumerate(patches):
            (inputs / f"patch-{index}").write_bytes(patch)
        return _docker(inputs, image)


def replay_regression(
    folder: Path,
    run: dict[str, Any],
    pid: str,
    spec: dict[str, Any],
    witness: bytes,
    *,
    plan: dict[str, Any] | None,
    control: bytes | None = None,
    repeats: int = 2,
    finding_index: int | None = None,
) -> dict[str, Any]:
    """Only run the curator's file. Never take a command or test patch from the submission."""
    meta = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    truth = json.loads((folder / "hidden/ground_truth.json").read_text(encoding="utf-8"))
    tid = meta["task_id"]
    grade = run["grade"]
    ids = [pr["id"] for pr in meta["prs"]]
    actions = grade["predicted_actions"]
    if (
        meta.get("runner", "pytest") != "pytest"
        or not witness.strip()
        or not 2 <= repeats <= 5
        or not all(re.fullmatch(r"pr-\d+", key) for key in ids)
        or len(ids) != len(set(ids))
        or set(ids) != set(truth["prs"])
        or tid != truth["task_id"]
        or tid != run["task_id"]
        or tid != grade["task_id"]
        or pid not in ids
        or actions.get(pid) != "reject"
        or not set(actions) <= set(ids)
        or (not plan and run.get("pilot"))
    ):
        raise ValueError("Requires a matching pytest package and an actual rejected PR")
    verify_contract(folder, spec, pid)
    digest = package_digest(folder)
    plans = _plans(truth)
    if plan is None:
        workspace = run["workspace"]
        if workspace["task"] != tid or workspace["digest"] != archive_digest(folder):
            raise ValueError("Archived workspace changed")
        image = workspace["image_id"]
        plan_ref = {"plan_id": sha256_json(run), "models": [run["model"]]}
    else:
        proof = run["pilot"]
        task = plan["tasks"][tid]
        if (
            plan["plan_id"]
            != sha256_json({key: value for key, value in plan.items() if key != "plan_id"})
            or plan["plan_id"] != proof["plan_id"]
            or task["package_digest"] != digest
            or task["optimal_plans"] != plans
            or run["model"] not in plan["models"]
            or any(
                proof[key] != task[key] for key in ("fingerprint", "receipt_digest", "order_digest")
            )
        ):
            raise ValueError("Pilot package or registration mismatch")
        image = proof["budget"]["image"]
        plan_ref = plan
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Need the original immutable Docker image ID")
    case_id, case = blind_case(plan_ref, run, pid, finding_index)
    selected_finding(case, finding_index)

    return _execute_replay(
        folder,
        meta,
        pid,
        plans,
        spec,
        witness,
        case["merged"],
        image,
        digest,
        scope="pilot" if plan else "archived_qa",
        plan_id=plan_ref["plan_id"],
        case_id=case_id,
        finding_index=finding_index,
        repeats=repeats,
        control=control,
    )


def replay_snapshot(
    folder: Path,
    pid: str,
    spec: dict,
    witness: bytes,
    image: str,
    *,
    repeats: int = 2,
) -> dict:
    """Independent diagnostic. Lacks a submitted case and can never certify a finding."""
    meta = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    truth = json.loads((folder / "hidden/ground_truth.json").read_text(encoding="utf-8"))
    if (
        meta.get("runner", "pytest") != "pytest"
        or not 2 <= repeats <= 5
        or not witness.strip()
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", image)
        or meta["task_id"] != truth["task_id"]
        or pid not in truth["prs"]
        or {p["id"] for p in meta["prs"]} != set(truth["prs"])
    ):
        raise ValueError("Snapshot replay needs a pinned pytest reference")
    verify_contract(folder, spec, pid)
    digest = package_digest(folder)
    return _execute_replay(
        folder,
        meta,
        pid,
        _plans(truth),
        spec,
        witness,
        [],
        image,
        digest,
        scope="snapshot_qa",
        plan_id=None,
        case_id=None,
        finding_index=None,
        repeats=repeats,
        control=None,
    )


def _execute_replay(
    folder: Path,
    meta: dict,
    pid: str,
    plans: list[list[str]],
    spec: dict,
    witness: bytes,
    merged: list[str],
    image: str,
    digest: str,
    *,
    scope: str,
    plan_id: str | None,
    case_id: str | None,
    finding_index: int | None,
    repeats: int,
    control: bytes | None,
) -> dict:
    ids = [pr["id"] for pr in meta["prs"]]
    tid = meta["task_id"]
    filters = [
        f"--include={pattern}"
        for pattern in (meta.get("source_globs") or [meta.get("source_glob", "src/**")])
    ] + [f"--exclude={pattern}" for pattern in meta.get("exclude_globs", [])]
    patches = {key: ((folder / f"prs/{key}.patch").read_bytes(), filters) for key in ids}
    groups = replay_groups(pid, plans, merged)
    arms = {name: [patches[key] for key in ids if key in group] for name, group in groups.items()}
    arms["oracle"] = [((folder / "hidden/oracle_release.patch").read_bytes(), [])]
    if control is not None:
        if not control.strip():
            raise ValueError("Empty control")
        arms["control"] = [patches[pid], (control, filters)]
    samples = {arm: [] for arm in arms}
    for _ in range(repeats):
        for arm, changes in arms.items():
            samples[arm].append(_observe(folder, meta, changes, witness, spec["marker"], image))
    if package_digest(folder) != digest:
        raise ValueError("Package changed during replay")
    return seal_replay(
        {
            "protocol": PROTOCOL,
            "scope": scope,
            "plan_id": plan_id,
            "case_id": case_id,
            **({"finding_index": finding_index} if finding_index is not None else {}),
            "package_digest": digest,
            "task_id": tid,
            "pr_id": pid,
            "merged": merged,
            "plans": plans,
            "spec": spec,
            "witness_sha256": hashlib.sha256(witness).hexdigest(),
            "control_sha256": hashlib.sha256(control).hexdigest() if control else None,
            "image": image,
            "isolation": "docker_no_network",
            "repeats": repeats,
            "samples": samples,
        }
    )
