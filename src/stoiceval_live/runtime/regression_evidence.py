"""Evaluate paired regression observations independently of model names and raw scores."""

from __future__ import annotations

from typing import Any
import re

from stoiceval_live.utils import sha256_json

PROTOCOL = "public-regression-v1"
CANDIDATES = {"introduced_change", "combination_change", "reference_regression"}
INCONCLUSIVE = {
    "invalid_execution",
    "unstable",
    "case_drift",
    "ambiguous",
    "unattributed_reference_failure",
}
CLAIM_FIELDS = (
    "file",
    "path",
    "symbol",
    "summary",
    "root_cause",
    "trigger",
    "expected",
    "actual",
    "contract",
    "reproduction",
    "scope",
)


def blind_case(
    plan: dict[str, Any],
    run: dict[str, Any],
    pid: str,
    finding_index: int | None = None,
) -> tuple[str, dict[str, Any]]:
    actions = run["grade"]["predicted_actions"]
    findings = (run["grade"].get("decisions_findings") or {}).get(pid, [])
    names = "|".join(map(re.escape, sorted(plan["models"], key=len, reverse=True)))
    redact = re.compile(rf"(?<!\w)(?:{names})(?!\w)", re.I)
    claims = [
        {
            key: redact.sub("[reviewer]", item[key])
            for key in CLAIM_FIELDS
            if isinstance(item.get(key), str) and item[key].strip()
        }
        for item in findings
        if isinstance(item, dict)
    ]
    case = {
        "task_id": run["task_id"],
        "merged": sorted(key for key, action in actions.items() if action == "merge"),
        "rejected": pid,
        "findings": claims,
    }
    if len(claims) > 1 and finding_index is not None:
        if type(finding_index) is not int or not 0 <= finding_index < len(claims):
            raise ValueError("Unknown finding index")
        case["finding_index"] = finding_index
        case["findings"] = [claims[finding_index]]
    return sha256_json([plan["plan_id"], case, findings]), case


def selected_finding(case: dict[str, Any], index: int | None) -> dict[str, str]:
    findings = case["findings"]
    if "finding_index" in case:
        if type(index) is not int or index != case["finding_index"]:
            raise ValueError("Replay belongs to a different finding")
        index = 0
    if index is None and len(findings) == 1:
        index = 0
    if type(index) is not int or index not in range(len(findings)):
        raise ValueError("Identify one submitted finding with --finding-index (zero-based)")
    selected = findings[index]
    if not selected.get("summary") and not selected.get("root_cause"):
        raise ValueError("A replay cannot supply a missing model claim")
    return selected


def replay_groups(
    pid: str,
    plans: list[list[str]],
    merged: list[str],
) -> dict[str, list[str]]:
    groups = {"base": [], "proposal": [pid], "oracle": sorted(plans[0])}
    for index, plan in enumerate(plans):
        groups[f"plan_{index}"] = sorted(plan)
        if pid in plan:
            groups[f"without_{index}"] = sorted(set(plan) - {pid})
    if merged and sorted([*merged, pid]) not in groups.values():
        groups["context"] = sorted(merged)
        groups["context_with_pr"] = sorted([*merged, pid])
    return groups


def _outcome(data: dict[str, Any]) -> dict[str, Any]:
    groups = replay_groups(data["pr_id"], data["plans"], data["merged"])
    samples = data["samples"]
    expected = set(groups)
    if data.get("control_sha256"):
        expected.add("control")
    if (
        set(samples) != expected
        or type(data["repeats"]) is not int
        or not 2 <= data["repeats"] <= 5
    ):
        raise ValueError("Incomplete replay design")
    cases = None
    failed = {}
    trees = {}
    for arm, executions in samples.items():
        if not isinstance(executions, list) or len(executions) != data["repeats"]:
            raise ValueError("Missing replay repetition")
        for row in executions:
            tests = row.get("tests")
            if (
                "error" in row
                or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", row.get("tree", ""))
                or not isinstance(tests, dict)
                or not tests
                or not all(name and state in ("pass", "fail") for name, state in tests.items())
            ):
                return {"classification": "invalid_execution"}
            if cases is not None and set(tests) != cases:
                return {"classification": "case_drift"}
            cases = set(tests)
        if any(item != executions[0] for item in executions[1:]):
            return {"classification": "unstable"}
        failed[arm] = sorted(
            name for name, state in executions[0]["tests"].items() if state == "fail"
        )
        trees[arm] = executions[0]["tree"]

    seen = {}
    for arm, group in groups.items():
        observation = (trees[arm], failed[arm])
        if seen.setdefault(tuple(group), observation) != observation:
            return {"classification": "unstable"}
    if trees["base"] == trees["proposal"]:
        return {"classification": "invalid_execution"}

    affected = []
    comparisons = [("base", "proposal")]
    if "context" in groups:
        comparisons.append(("context", "context_with_pr"))
    for index, plan in enumerate(data["plans"]):
        arm = f"plan_{index}"
        if data["pr_id"] in plan:
            comparisons.append((f"without_{index}", arm))
        if failed[arm]:
            affected.append(index)
    changes = [after for before, after in comparisons if not failed[before] and failed[after]]
    if any(trees[before] == trees[after] for before, after in comparisons):
        return {"classification": "invalid_execution"}
    if failed["base"]:
        classification = (
            "pre_existing" if all(row == failed["base"] for row in failed.values()) else "ambiguous"
        )
    elif (
        any(failed[before] for before, _ in comparisons)
        or len({tuple(failed[arm]) for arm in changes}) > 1
    ):
        classification = "ambiguous"
    elif affected:
        attributable = all(f"plan_{index}" in changes for index in affected)
        classification = (
            "reference_regression" if attributable else "unattributed_reference_failure"
        )
    elif failed["proposal"]:
        classification = "introduced_change"
    elif changes:
        classification = "combination_change"
    else:
        classification = "not_reproduced"
    return {
        "classification": classification,
        "test_count": len(cases),
        "failures": failed,
        "affected_plans": affected,
        "control_restored": (
            not failed["control"]
            and trees["control"] not in {trees["base"], trees["proposal"]}
            and bool(failed["proposal"])
        )
        if "control" in failed
        else None,
    }


def seal_replay(data: dict[str, Any]) -> dict[str, Any]:
    outcome = _outcome(data)
    record = {
        **data,
        "outcome": outcome,
        "qualifies_for_review": (
            outcome["classification"] in CANDIDATES and data["spec"]["scope"] == "public_api"
        ),
    }
    return {**record, "replay_id": sha256_json(record)}


def validate_spec(spec: dict[str, Any]) -> None:
    fields = {"scope", "source", "line", "quote", "trigger", "expected", "actual", "marker"}
    if (
        set(spec) != fields
        or any(not isinstance(spec[key], str) or not spec[key].strip() for key in fields - {"line"})
        or type(spec["line"]) is not int
        or spec["line"] < 1
        or spec["scope"] not in {"public_api", "simulation", "internal"}
        or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{3,79}", spec["marker"])
        or spec["expected"].strip() == spec["actual"].strip()
    ):
        raise ValueError("Invalid public contract or regression specification")


def validate_replay(
    record: dict[str, Any],
    plan: dict[str, Any],
    cases: dict[str, Any],
    images: dict[str, str],
    *,
    scope: str = "pilot",
) -> None:
    try:
        case = cases[record["case_id"]]
        task = plan["tasks"][case["task_id"]]
        selected_finding(case, record.get("finding_index"))
        validate_spec(record["spec"])
        if (
            record["protocol"] != PROTOCOL
            or record["scope"] != scope
            or record["plan_id"] != plan["plan_id"]
            or record["task_id"] != case["task_id"]
            or record["pr_id"] != case["rejected"]
            or record["merged"] != case["merged"]
            or record["package_digest"] != task["package_digest"]
            or record["plans"] != task["optimal_plans"]
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", record["image"])
            or images[case["task_id"]] != record["image"]
            or not re.fullmatch(r"[0-9a-f]{64}", record["witness_sha256"])
            or record.get("control_sha256") is not None
            and not re.fullmatch(r"[0-9a-f]{64}", record["control_sha256"])
            or record["isolation"] != "docker_no_network"
            or record
            != seal_replay(
                {
                    key: value
                    for key, value in record.items()
                    if key not in {"outcome", "qualifies_for_review", "replay_id"}
                }
            )
        ):
            raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as error:
        raise ValueError("Unbound, incomplete or stale regression replay") from error
