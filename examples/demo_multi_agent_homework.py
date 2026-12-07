"""Zero-API-key offline demo for Multi-Agent PR Review, Protocol, HITL, and Comparison.

Run:
    python examples/demo_multi_agent_homework.py
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.engine.review_compare import run_single_vs_multi_compare
from stoiceval_live.engine.review_pipeline import run_multi_agent_review_eval
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.review_packager import build_review_package
from stoiceval_live.select.review_miner import ReviewAnchor, ReviewSnapshotCandidate
from stoiceval_live.supervision.hitl import (
    CheckpointHitlHandler,
    HitlResponse,
    save_hitl_decision,
)
from stoiceval_live.supervision.multi_agent import FINDER_SCHEMA, VOTER_SCHEMA
from stoiceval_live.supervision.protocol import MessageBus, ProtocolViolationError
from stoiceval_live.utils import atomic_write_json


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _make_pr_pkg(
    root: Path,
    *,
    name: str,
    pr_number: int,
    label: str,
    title: str,
    file_rel: str,
    base_code: str,
    head_code: str,
    anchors: list[ReviewAnchor] | None = None,
) -> Path:
    repo = root / f"src_{name}"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "demo@example.com")
    _git(repo, "config", "user.name", "Demo")

    target = repo / file_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(base_code, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    target.write_text(head_code, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "pr")
    head_sha = _git(repo, "rev-parse", "HEAD")

    cand = ReviewSnapshotCandidate(
        repo="acme/demo",
        pr_number=pr_number,
        label=label,
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-12-01T00:00:00Z",
        title=title,
        body="Automated PR review demo task.",
        changed_files=[file_rel],
        hardware="cpu",
        anchors=anchors or [],
    )
    return build_review_package(cand, repo, root / "packages" / f"demo-pr-{pr_number}")


def _build_demo_llm() -> CallableLLMProvider:
    poc_patch = (
        "diff --git a/test_poc_add.py b/test_poc_add.py\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/test_poc_add.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from calc import add\n"
        "+\n"
        "+def test_add_positive():\n"
        "+    assert add(2, 3) == 5\n"
    )

    def handler(prompt: str, instructions: str, schema: dict[str, Any], _model: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        req = set(schema.get("required") or [])
        patch_text = payload.get("pr_patch_excerpt") or ""

        # 1. Parallel Finder lenses
        if req == set(FINDER_SCHEMA["required"]):
            lens = payload["lens"]
            if "return a - b" in patch_text and lens == "correctness_and_regression":
                return {
                    "lens": lens,
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "f-calc",
                            "severity": "blocking",
                            "category": "correctness",
                            "path": "calc.py",
                            "line": 2,
                            "summary": "add() subtracts b instead of adding",
                            "evidence": "+    return a - b",
                            "suggested_action": "Use a + b",
                        }
                    ],
                }
            if "items[:limit + 1]" in patch_text and lens == "correctness_and_regression":
                return {
                    "lens": lens,
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "f-page",
                            "severity": "blocking",
                            "category": "correctness",
                            "path": "paginate.py",
                            "line": 2,
                            "summary": "Off-by-one slice returns limit + 1 items",
                            "evidence": "+    return items[:limit + 1]",
                            "suggested_action": "Slice items[:limit]",
                        }
                    ],
                }
            if "fast_zero_guard" in patch_text and lens == "architecture_and_performance":
                # Speculative nit that Voters should filter out
                return {
                    "lens": lens,
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "f-nit",
                            "severity": "blocking",
                            "category": "performance",
                            "path": "math_ops.py",
                            "line": 2,
                            "summary": "Redundant fast-path guard for zero operand",
                            "evidence": "if a == 0 or b == 0",
                            "suggested_action": "Inline multiplication",
                        }
                    ],
                }
            return {"lens": lens, "no_issues": True, "findings": []}

        # 2. Independent Voters
        if req == set(VOTER_SCHEMA["required"]):
            v_idx = int(payload.get("voter_index", 0))
            votes = []
            for cand in payload.get("candidate_findings") or []:
                summary = cand["summary"]
                if "subtracts b" in summary:
                    votes.append(
                        {
                            "finding_id": cand["id"],
                            "verdict": "confirm",
                            "adjusted_severity": "blocking",
                            "reason": "Direct arithmetic regression in add()",
                        }
                    )
                elif "Off-by-one" in summary:
                    # Split vote: voter 0 confirms, voter 1 doubts -> triggers HITL on disagreement!
                    if v_idx == 0:
                        votes.append(
                            {
                                "finding_id": cand["id"],
                                "verdict": "confirm",
                                "adjusted_severity": "blocking",
                                "reason": "Slice returns 1 extra item when limit > 0",
                            }
                        )
                    else:
                        votes.append(
                            {
                                "finding_id": cand["id"],
                                "verdict": "reject",
                                "adjusted_severity": "nit",
                                "reason": "Unclear if caller expects sentinel item",
                            }
                        )
                else:
                    votes.append(
                        {
                            "finding_id": cand["id"],
                            "verdict": "reject",
                            "adjusted_severity": "nit",
                            "reason": "Safe fast-path optimization, not a bug",
                        }
                    )
            return {"votes": votes}

        # 3. Single-Agent quick baseline vs Multi-Agent Synthesizer
        is_synthesizer = "confirmed_blocking" in payload
        if not is_synthesizer:
            # Single-agent baseline: false-blocks clean PR, misses PoC on buggy PRs
            if "fast_zero_guard" in patch_text:
                return {
                    "decision": "request_changes",
                    "confidence": 0.72,
                    "issues": [
                        {
                            "path": "math_ops.py",
                            "line": 2,
                            "category": "performance",
                            "summary": "Unnecessary fast-path zero check",
                        }
                    ],
                    "poc_patch": "",
                    "poc_test_cmd": "",
                }
            if "return a - b" in patch_text:
                return {
                    "decision": "request_changes",
                    "confidence": 0.80,
                    "issues": [
                        {
                            "path": "calc.py",
                            "line": 2,
                            "category": "correctness",
                            "summary": "Potential sign error in add()",
                        }
                    ],
                    "poc_patch": "",
                    "poc_test_cmd": "",
                }
            return {
                "decision": "merge_ready",
                "confidence": 0.65,
                "issues": [],
                "poc_patch": "",
                "poc_test_cmd": "",
            }

        # Multi-Agent Synthesizer: builds precise issues + executable PoC
        confirmed = payload["confirmed_blocking"]
        first = confirmed[0]
        if first["path"] == "calc.py":
            return {
                "decision": "reject",
                "confidence": 0.96,
                "issues": [
                    {
                        "path": "calc.py",
                        "line": 2,
                        "category": "correctness",
                        "summary": first["summary"],
                    }
                ],
                "poc_patch": poc_patch,
                "poc_test_cmd": "python3 -c \"import test_poc_add; test_poc_add.test_add_positive()\"",
            }
        return {
            "decision": "request_changes",
            "confidence": 0.92,
            "issues": [
                {
                    "path": first["path"],
                    "line": first["line"],
                    "category": first["category"],
                    "summary": first["summary"],
                }
            ],
            "poc_patch": "",
            "poc_test_cmd": "",
        }

    return CallableLLMProvider(handler)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="stoicreview-homework-") as td:
        root = Path(td)
        pkg1 = _make_pr_pkg(
            root,
            name="clean_mul",
            pr_number=101,
            label="merge_ready",
            title="Add fast_zero_guard in multiply",
            file_rel="math_ops.py",
            base_code="def multiply(a: int, b: int) -> int:\n    return a * b\n",
            head_code=(
                "def multiply(a: int, b: int) -> int:\n"
                "    # fast_zero_guard\n"
                "    if a == 0 or b == 0:\n"
                "        return 0\n"
                "    return a * b\n"
            ),
        )
        pkg2 = _make_pr_pkg(
            root,
            name="split_paginate",
            pr_number=102,
            label="request_changes",
            title="Slice items in paginate_items",
            file_rel="paginate.py",
            base_code="def paginate_items(items: list[int], limit: int) -> list[int]:\n    return items[:limit]\n",
            head_code="def paginate_items(items: list[int], limit: int) -> list[int]:\n    return items[:limit + 1]\n",
            anchors=[ReviewAnchor(path="paginate.py", line=2, summary="off-by-one slice")],
        )
        pkg3 = _make_pr_pkg(
            root,
            name="buggy_add",
            pr_number=103,
            label="reverted",
            title="Update add helper",
            file_rel="calc.py",
            base_code="def add(a: int, b: int) -> int:\n    return a + b\n",
            head_code="def add(a: int, b: int) -> int:\n    return a - b\n",
            anchors=[ReviewAnchor(path="calc.py", line=2, summary="subtracts instead of adds")],
        )

        pkgs_dir = root / "packages"
        entries = []
        for p in (pkg1, pkg2, pkg3):
            gt = json.loads((p / "ground_truth.json").read_text(encoding="utf-8"))
            entries.append(
                {
                    "task_id": gt["task_id"],
                    "repo": gt["repo"],
                    "label": gt["label"],
                    "status": "ok",
                    "package_dir": str(p),
                }
            )
        atomic_write_json(
            pkgs_dir / "manifest.json",
            {"total": 3, "succeeded": 3, "failed": 0, "tasks": entries},
        )

        # Showcase 1: Protocol-level blind isolation enforcement
        bus_check = MessageBus(trace_id="isolation-demo")
        try:
            bus_check.emit(
                sender="orchestrator",
                recipient="finder:correctness",
                performative="ASSIGN_REVIEW",
                payload_schema="finder_assignment.v1",
                payload={"ground_truth": {"label": "reverted"}},
            )
        except ProtocolViolationError as exc:
            print(f"[Protocol Isolation Verified] Blocked forbidden leakage: {exc}")

        # Showcase 2: HITL Checkpoint Pause -> Human Decision -> Resume -> Pitfall Memory
        llm = _build_demo_llm()
        mem = PitfallMemoryStore(root / "pitfall_memory")
        ckpt_dir = root / "hitl_ckpts"
        split_tid = entries[1]["task_id"]

        paused = run_multi_agent_review_eval(
            pkgs_dir,
            llm=llm,
            model="demo-model",
            review_depth="deep",
            voter_count=2,
            task_ids=[split_tid],
            hitl_handler=CheckpointHitlHandler(ckpt_dir),
            agent_memory=mem,
            trace_dir=root / "hitl_traces",
        )
        ckpt_path = Path(paused["tasks"][0]["checkpoint"])
        print(f"[HITL Paused] status={paused['tasks'][0]['status']} checkpoint={ckpt_path.name}")

        save_hitl_decision(
            ckpt_path,
            HitlResponse(
                action="confirm_blocking",
                note="Confirmed off-by-one slice defect in paginate_items; always block limit+1 slices.",
            ),
        )
        resumed = run_multi_agent_review_eval(
            pkgs_dir,
            llm=llm,
            model="demo-model",
            review_depth="deep",
            voter_count=2,
            task_ids=[split_tid],
            hitl_handler=CheckpointHitlHandler(ckpt_dir),
            agent_memory=mem,
            trace_dir=root / "hitl_traces",
        )
        mem_facts = len(mem.load_snapshot().get("facts") or {})
        print(
            f"[HITL Resumed] status={resumed['tasks'][0]['status']} "
            f"decision={resumed['tasks'][0]['grade']['predicted_decision']} "
            f"score={resumed['tasks'][0]['grade']['normalized_score']}% "
            f"memory_facts={mem_facts}\n"
        )

        # Showcase 3: Full Single-Agent vs Multi-Agent Comparison Report
        compare_dir = root / "compare_out"
        run_single_vs_multi_compare(
            pkgs_dir,
            llm=llm,
            model="demo-model",
            multi_depth="deep",
            voter_count=2,
            verify_poc=True,
            out_dir=compare_dir,
        )
        print((compare_dir / "COMPARISON_REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
