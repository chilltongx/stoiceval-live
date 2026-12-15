"""Portable contract library shared by coding, review, and executable release calibration."""

from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA = "stoiceval.behavior.v1"
TRANSITIONS = {
    "Feature": ("fail", "pass"),
    "Defect": ("pass", "fail"),
    "Fix": ("fail", "pass"),
}


def identity(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class BehaviorLibrary:
    def __init__(self) -> None:
        self.contracts: dict[str, dict[str, Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}

    def contract(self, repo: str, statement: str, source: str) -> str:
        value = {
            "repo": repo.lower().strip(),
            "statement": statement.strip(),
            "source": source.strip(),
        }
        if not all(value.values()):
            raise ValueError("A contract needs a repository, behavior and source")
        key = identity(value)
        self.contracts[key] = value
        return key

    def record(
        self,
        kind: str,
        contract_id: str,
        *,
        base: str,
        initial: str,
        final: str,
        checks: list[str],
        outcomes: tuple[str, str],
        task_id: str,
        defect: str | None = None,
    ) -> str:
        if contract_id not in self.contracts or kind not in TRANSITIONS:
            raise ValueError("Unknown contract or evidence kind")
        if not all((base, initial, final, task_id, checks)) or initial == final or not all(checks):
            raise ValueError("Missing or identical evidence states")
        if tuple(outcomes) != TRANSITIONS[kind]:
            raise ValueError(f"Invalid transition for {kind}")
        value = {
            "kind": kind,
            "contract_id": contract_id,
            "base": base,
            "initial": initial,
            "final": final,
            "checks": sorted(set(checks)),
            "outcomes": list(outcomes),
            "task_id": task_id,
            "defect": defect,
        }
        if kind == "Fix":
            origin = self.records.get(defect or "")
            if (
                not origin
                or origin["kind"] != "Defect"
                or origin["final"] != initial
                or final == origin["initial"]
                or any(origin[key] != value[key] for key in ("contract_id", "checks", "base"))
            ):
                raise ValueError(
                    "A fix must replay the same defect, base and checks, not roll back"
                )
        elif defect is not None:
            raise ValueError("Only Fix can refer to a defect")
        key = identity(value)
        self.records[key] = value
        return key

    def include(self, data: dict[str, Any]) -> None:
        if data.get("schema") != SCHEMA:
            raise ValueError("Incompatible evidence schema")
        for key, value in data["contracts"].items():
            if self.contract(**value) != key:
                raise ValueError("Contract digest mismatch")
        for key, value in sorted(
            data["records"].items(), key=lambda item: item[1]["kind"] == "Fix"
        ):
            if self.record(**value) != key:
                raise ValueError("Evidence digest mismatch")

    def export(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "contracts": self.contracts, "records": self.records}
