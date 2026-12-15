"""Controller-owned submission and grade records. Also ships with the standalone L3 runner.

Checksums detect drift and bind reports to their inputs. They are not signatures.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

PROTOCOL = "stoiceval.sandbox.v2"
ARTIFACTS = ("candidate_source.patch", "merged_branches.json", "decisions.json")


def digest(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    """Replace a derived view atomically. Historical records use exclusive creation."""
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def artifact_hashes(folder: Path) -> dict[str, str]:
    result = {}
    for name in ARTIFACTS:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing sealed artifact: {name}")
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def execution_status(execution: dict) -> str:
    if not execution:
        return "not_started"
    stop = execution.get("stop_reason") or execution.get("last_stop_reason")
    if execution.get("timed_out"):
        return "deadline"
    if execution.get("returncode") != 0 or stop in {"error", "aborted"}:
        return "execution_error"
    if stop in {"length", "max_turns", "budget_exhausted"}:
        return "budget_exhausted"
    if stop in {"completed", "stop"}:
        return "completed"
    return "unconfirmed"


def outcome(run: dict) -> dict:
    """Three independent axes. A graded deadline submission need not be a normal exit."""
    grade = run.get("grade") or {}
    status = grade.get("status", "NOT_EVALUATED")
    state = execution_status(run.get("execution") or {})
    sealed = run.get("submission") or {}
    infra = (
        state in {"not_started", "execution_error", "unconfirmed"}
        or status not in {"PASS", "FAIL", "INVALID_PATCH", "NO_SUBMISSION"}
        or run.get("preflight", {}).get("passed") is not True
    )
    return {
        "execution": state,
        "completed": state == "completed",
        "submitted": bool(sealed),
        "grade_status": status,
        "infra_error": infra,
        "deadline_delivery": None if infra else bool(sealed and status == "PASS"),
        "strict_eligible": not infra
        and state == "completed"
        and status in {"PASS", "FAIL", "NO_SUBMISSION", "INVALID_PATCH"},
    }


def _body(run: dict) -> dict:
    return {k: v for k, v in run.items() if k != "revision"}


def check_record(run: dict) -> None:
    rev = run["revision"]
    if rev.get("id") != digest(
        {**_body(run), "revision": {k: v for k, v in rev.items() if k != "id"}}
    ):
        raise ValueError("Grade revision checksum mismatch")
    if run.get("sandbox_protocol") != PROTOCOL or run.get("outcome") != outcome(run):
        raise ValueError("Inconsistent sandbox outcome")
    seal = run.get("submission")
    if seal:
        if (
            set(seal["files"]) != set(ARTIFACTS)
            or any(not re.fullmatch("[a-f0-9]{64}", value) for value in seal["files"].values())
            or seal["id"] != digest({k: v for k, v in seal.items() if k != "id"})
            or not 0 <= seal["elapsed_ns"] <= run["budget"]["timeout_sec"] * 10**9
        ):
            raise ValueError("Missing, altered or late submission")
    grade = run["grade"]
    if grade["status"] not in {"NOT_EVALUATED", "NO_SUBMISSION", "INVALID_PATCH", "PASS", "FAIL"}:
        raise ValueError("Unknown grading status")
    if grade["status"] != "NOT_EVALUATED":
        budget, execution = run["budget"], run["execution"]
        if (
            not re.fullmatch(r"sha256:[a-f0-9]{64}", budget.get("image", ""))
            or execution.get("docker_image", budget["image"]) != budget["image"]
            or run["preflight"].get("image") != budget["image"]
            or run.get("isolation") != "docker"
            or run["outcome"]["infra_error"]
            or grade.get("task_id") != run["task_id"]
        ):
            raise ValueError("Grading requires a pinned preflight and valid execution")
    if grade["status"] in {"NO_SUBMISSION", "INVALID_PATCH"}:
        if (
            bool(seal) != (grade["status"] == "INVALID_PATCH")
            or grade.get("resolved") != 0
            or grade.get("maintainer_score") != 0
            or run["grade_returncode"] != 1
            or not run.get("preflight", {}).get("passed")
        ):
            raise ValueError("Bad non-delivery receipt")
    if grade["status"] in {"PASS", "FAIL"}:
        measurement = grade.get("test_receipt", {})
        preflight = run.get("preflight", {})
        reference = preflight.get("oracle", {})
        if (
            not seal
            or not preflight.get("passed")
            or preflight.get("image") != run["budget"]["image"]
            or (grade.get("verifier") or {}).get("image") != run["budget"]["image"]
            or grade["verifier"].get("network") != "none"
            or grade["verifier"].get("build_target") != "ephemeral"
            or grade["verifier"].get("seed_sha256") != run["budget"].get("seed_sha256")
            or grade.get("resolved") != int(grade["status"] == "PASS")
            or not isinstance(grade.get("maintainer_score"), (float, int))
            or not 0 <= grade["maintainer_score"] <= 100
            or grade.get("task_id") != run["task_id"]
            or not measurement.get("required")
            or not measurement.get("executed")
            or not all(
                re.fullmatch(r"[a-f0-9]{64}", measurement.get(key, ""))
                for key in ("executed_sha256", "required_sha256", "outcomes_sha256")
            )
            or measurement.get("required_sha256") != reference.get("required_sha256")
            or measurement.get("executed_sha256") != reference.get("executed_sha256")
            or run["grade_returncode"] != int(grade["status"] != "PASS")
        ):
            raise ValueError("Grade is not bound to a preflight and sealed submission")


def load_run(path: Path) -> dict:
    """Accept historical unversioned files, verify all views and predecessors for v2."""
    run = read(path)
    root = path.parent
    if "sandbox_protocol" not in run and "revision" not in run:
        if path.name == "run_meta.json" and (root / "revisions").is_dir():
            raise ValueError("Missing sandbox revision")
        current_grade = root / "grade.json"
        if path.name == "run_meta.json" and current_grade.is_file() and run.get("grade"):
            view = read(current_grade)
            if any(view.get(k) != run["grade"].get(k) for k in ("status", "maintainer_score")):
                raise ValueError("Conflicting historical grade and run metadata")
        return run
    check_record(run)
    if read(root / "grade.json") != run["grade"]:
        raise ValueError("Conflicting grade and run metadata")
    if run.get("submission"):
        folder = root / "submissions" / run["submission"]["id"]
        if (
            run["submission"]["files"] != artifact_hashes(root / "grading")
            or run["submission"]["files"] != artifact_hashes(folder)
            or read(folder / "seal.json") != run["submission"]
        ):
            raise ValueError("Sealed submission changed")
    current = run
    count = run["revision"]["number"]
    if count < 1 or count != len(list((root / "revisions").glob("*.json"))):
        raise ValueError("Incomplete grade history")
    for index in range(count, 0, -1):
        item = read(root / "revisions" / f"{index:04}.json")
        check_record(item)
        if (
            item["revision"]["number"] != index
            or (index == count and item != run)
            or (index < count and item["revision"]["id"] != current["revision"]["previous"])
            or any(
                item.get(k) != run.get(k)
                for k in (
                    "task_id",
                    "model",
                    "run_id",
                    "submission",
                    "execution",
                    "package_digest",
                )
            )
        ):
            raise ValueError("Broken grade history")
        current = item
    if current["revision"]["previous"] is not None:
        raise ValueError("Missing initial grade")
    return run


def publish(root: Path, run: dict, *, reason: str, previous: dict | None = None) -> dict:
    """Append an immutable receipt; readers reject partial or conflicting compatibility views."""
    if not reason.strip():
        raise ValueError("A grade revision needs a reason")
    if previous is not None:
        if load_run(root / "run_meta.json") != previous or any(
            run.get(k) != previous.get(k)
            for k in ("task_id", "model", "run_id", "submission", "execution", "package_digest")
        ):
            raise ValueError("Regrade changed the submitted work or the active revision")
    elif (root / "run_meta.json").exists() or (root / "grade.json").exists():
        raise FileExistsError("Use a new run directory or an explicit regrade")
    if run.get("submission") and run["submission"]["files"] != artifact_hashes(root / "grading"):
        raise ValueError("Sealed submission changed")
    last = previous["revision"] if previous else {}
    data = {
        **_body(run),
        "sandbox_protocol": PROTOCOL,
        "outcome": outcome(run),
        "revision": {
            "number": last.get("number", 0) + 1,
            "previous": last.get("id"),
            "reason": reason,
            "at": datetime.now(timezone.utc).isoformat(),
        },
    }
    data["revision"]["id"] = digest(data)
    check_record(data)
    history = root / "revisions"
    history.mkdir(mode=0o700, exist_ok=True)
    with (history / f"{data['revision']['number']:04}.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    write(root / "grade.json", data["grade"])
    write(root / "run_meta.json", data)
    return data


def audit_files(paths: list[Path]) -> dict:
    """Reconcile an explicit set of runs without executing any user-supplied code."""
    seen = set()
    rows = []
    for index, path in enumerate(paths):
        row = {"index": index, "run": str(path)}
        rows.append(row)
        try:
            data = read(path)
            row.update(task_id=data.get("task_id"), model=data.get("model"))
            run = load_run(path)
            if run.get("sandbox_protocol") != PROTOCOL:
                row.update(
                    status="historical_unverified",
                    timed_out=(run.get("execution") or {}).get("timed_out"),
                )
                continue
            if run["run_id"] in seen:
                raise ValueError("Duplicate run ID")
            seen.add(run["run_id"])
            row.update(
                status="verified" if run["outcome"]["strict_eligible"] else "excluded",
                revision=run["revision"]["id"],
                versions=run["revision"]["number"],
                outcome=run["outcome"],
            )
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
            row.update(status="invalid", reason=str(error)[:200])
    counts = {
        key: sum(row["status"] == key for row in rows)
        for key in ("verified", "excluded", "historical_unverified", "invalid")
    }
    return {
        "schema": "stoiceval.sandbox.audit.v1",
        "status": "PASS" if rows and counts["verified"] == len(rows) else "HOLD",
        "counts": counts,
        "runs": rows,
    }
