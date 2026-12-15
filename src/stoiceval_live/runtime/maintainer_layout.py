"""Label-independent PR presentation and deterministic position-only controls."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
from math import comb
from pathlib import Path
import re
from typing import Any

LAYOUT_VERSION = "blind-order-v1"


def package_digest(folder: Path, *, include_truth: bool = True) -> str:
    files = [folder / name for name in ("task.json", "instruction.md", "base.tar.gz")]
    for subdir in ("hidden", "prs"):
        files.extend(
            sorted(
                path
                for path in (folder / subdir).rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
        )
    digest = hashlib.sha256()
    for path in files:
        if not include_truth and path == folder / "hidden/ground_truth.json":
            continue
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def calibration_digest(folder: Path, truth: dict[str, Any]) -> str:
    """Bind measured outcomes to the actual suite before meta-evaluation can issue a receipt."""
    inputs = package_digest(folder, include_truth=False)
    results = {key: value for key, value in truth.items() if key != "calibration_digest"}
    body = json.dumps([inputs, results], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def preservation_gaps(folder: Path, truth: dict[str, Any], *, building: bool = False) -> list[str]:
    """Check that each proposed feature has its own sensitive compatibility test."""
    owners = set(truth.get("a_feature_map", {}))
    preserved = truth.get("preservation_map", {})
    controls = truth.get("preservation_controls", {})
    baseline = set(truth.get("p2p_tests", []))
    gaps = []
    if not building and truth.get("calibration_digest") != calibration_digest(folder, truth):
        gaps.append("stale_calibration")
    if not owners or set(preserved) != owners or set(controls) - owners:
        gaps.append("unbound_preservation_map")
    for pid in sorted(owners):
        checks = set(preserved.get(pid, []))
        control = controls.get(pid, {})
        patch = folder / "hidden" / "preservation" / f"{pid}.patch"
        if (
            not checks
            or not checks <= baseline
            or any(f"test_preserve_{pid.replace('-', '_')}_" not in test for test in checks)
        ):
            gaps.append(f"{pid}:missing_preservation")
        elif (
            not patch.is_file()
            or not patch.stat().st_size
            or hashlib.sha256(patch.read_bytes()).hexdigest() != control.get("mutation_sha256")
            or not set(control.get("killed_by", [])) <= checks
            or not control.get("killed_by")
            or control.get("repeats") != 2
        ):
            gaps.append(f"{pid}:unverified_preservation")
    return gaps


def display_order(ids: Iterable[str], fingerprint: str) -> list[str]:
    keys = list(ids)
    if not keys or len(keys) != len(set(keys)) or not fingerprint:
        raise ValueError("Need distinct IDs and a frozen fingerprint")
    return sorted(
        keys,
        key=lambda pid: hashlib.sha256(f"{LAYOUT_VERSION}:{fingerprint}:{pid}".encode()).digest(),
    )


def layout_digest(order: list[str]) -> str:
    return hashlib.sha256(json.dumps(order, separators=(",", ":")).encode()).hexdigest()


def aliases(prs: list[dict[str, Any]], order: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Map public IDs and branch names back to the private scoring namespace."""
    branches = {pr["id"]: pr["branch"] for pr in prs}
    if (
        len(branches) != len(prs)
        or len(set(branches.values())) != len(prs)
        or len(order) != len(prs)
        or set(order) != branches.keys()
    ):
        raise ValueError("Presentation must be a bijection over the frozen candidates")
    binding = dict(zip(sorted(branches), order, strict=True))
    return binding, {branches[shown]: branches[actual] for shown, actual in binding.items()}


def rename_mentions(text: str, binding: dict[str, str], branches: dict[str, str]) -> str:
    inverse = {actual: shown for shown, actual in {**binding, **branches}.items()}
    return re.sub(r"\bpr[-/]\d+\b", lambda match: inverse.get(match[0], match[0]), text)


def restore_submission(
    prs: list[dict[str, Any]],
    order: list[str],
    decisions: dict[str, Any] | None,
    merged: set[str] | None,
) -> tuple[dict[str, Any] | None, set[str] | None]:
    binding, branches = aliases(prs, order)
    if isinstance(decisions, dict):
        entries = decisions.get("prs", decisions)
        if isinstance(entries, dict):
            canonical = {
                actual: entries[shown] for shown, actual in binding.items() if shown in entries
            }
            decisions = {**decisions, "prs": canonical} if "prs" in decisions else canonical
    if merged is not None:
        merged = {branches.get(name, name) for name in merged}
    return decisions, merged


def position_controls(order: list[str], optimal: list[list[str]]) -> dict[str, dict[str, Any]]:
    """Test fixed, label-blind policies against every acceptable delivery plan."""
    acceptable = {frozenset(plan) for plan in optimal}
    if not acceptable or not all(plan <= set(order) for plan in acceptable):
        raise ValueError("No valid optimal plans")
    half = len(order) // 2
    policies = {
        "odd": order[::2],
        "even": order[1::2],
        "prefix_floor": order[:half],
        "prefix_ceil": order[: len(order) - half],
        "suffix_floor": order[len(order) - half :],
        "suffix_ceil": order[half:],
    }
    return {
        name: {
            "optimal": frozenset(chosen) in acceptable,
            "random_order_matches": sum(len(plan) == len(chosen) for plan in acceptable),
            "possible_sets": comb(len(order), len(chosen)),
        }
        for name, chosen in policies.items()
    }


def audit_positions(layouts: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Compare position hits to task-specific chance; never filter a single lucky guess."""
    scores = {}
    alerts = []
    for name in sorted(layouts[0] if layouts else []):
        hits = 0
        distribution = [1.0]
        for row in layouts:
            check = row[name]
            hits += int(check["optimal"])
            chance = check["random_order_matches"] / check["possible_sets"]
            extended = [0.0] * (len(distribution) + 1)
            for index, probability in enumerate(distribution):
                extended[index] += probability * (1 - chance)
                extended[index + 1] += probability * chance
            distribution = extended
        tail = min(1.0, sum(distribution[hits:]) * len(layouts[0]))
        scores[name] = {"optimal_hits": hits, "adjusted_tail": tail}
        if hits >= 3 and tail < 0.01:
            alerts.append(name)
    return {"tasks": len(layouts), "policies": scores, "alerts": alerts}
