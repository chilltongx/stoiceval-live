"""Tests for inter-agent protocol, HITL escalation/checkpointing, comparison, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.cli import _build_parser
from stoiceval_live.engine.review_compare import (
    compare_review_reports,
    render_comparison_markdown,
    run_single_vs_multi_compare,
)
from stoiceval_live.engine.review_pipeline import (
    review_pr_package_multi_agent,
    run_multi_agent_review_eval,
)
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.review_packager import build_review_package
from stoiceval_live.select.review_miner import ReviewAnchor, ReviewSnapshotCandidate
from stoiceval_live.supervision.hitl import (
    HITL_DISAGREEMENT,
    HITL_PRE_BLOCK_SIGNOFF,
    CheckpointHitlHandler,
    HitlPauseException,
    HitlResponse,
    ScriptedHitlHandler,
    save_hitl_decision,
)
from stoiceval_live.supervision.multi_agent import (
    FINDER_SCHEMA,
    VOTER_SCHEMA,
    should_run_security_lens,
    slice_baseline_around_hunks,
    slice_payload_for_findings,
)
from stoiceval_live.supervision.protocol import (
    BLIND_AGENT_PREFIXES,
    AgentMessage,
    MessageBus,
    ProtocolViolationError,
    export_mermaid_sequence,
    load_messages,
    summarize_trace,
    validate_message,
)
from stoiceval_live.utils import atomic_write_json


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _make_pr_pkg(
    tmp_path: Path,
    *,
    name: str,
    pr_number: int,
    label: str,
    file_rel: str = "calc.py",
    base_code: str = "def add(a: int, b: int) -> int:\n    return a + b\n",
    head_code: str = "def add(a: int, b: int) -> int:\n    return a - b\n",
    anchors: list[ReviewAnchor] | None = None,
) -> Path:
    repo = tmp_path / f"src_{name}"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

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
        repo="pytest-dev/pytest",
        pr_number=pr_number,
        label=label,
        base_sha=base_sha,
        head_sha=head_sha,
        snapshot_ts="2026-06-01T00:00:00Z",
        title=f"PR {pr_number}",
        body="Updates logic.",
        changed_files=[file_rel],
        hardware="cpu",
        anchors=anchors or [],
    )
    return build_review_package(cand, repo, tmp_path / f"pkg_{name}")


def test_protocol_envelope_roundtrip_isolation_and_mermaid(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces" / "t1.messages.jsonl"
    bus = MessageBus(trace_id="t1", trace_path=trace_file)

    m1 = bus.emit(
        sender="orchestrator",
        recipient="finder:correctness",
        performative="ASSIGN_REVIEW",
        payload_schema="finder_assignment.v1",
        payload={"lens": "correctness", "changed_files": ["calc.py"]},
    )
    m2 = bus.emit(
        sender="finder:correctness",
        recipient="orchestrator",
        performative="FINDING_REPORT",
        payload_schema="finder_report.v1",
        payload={"lens": "correctness", "findings": [{"id": "f1"}]},
        parent_msg_id=m1.msg_id,
        metrics={"usage": {"total_tokens": 120}, "seconds": 1.25},
    )
    assert m1.envelope_sha256
    assert m2.parent_msg_id == m1.msg_id

    # Roundtrip from dict & JSONL
    reloaded = load_messages(trace_file)
    assert [m.msg_id for m in reloaded] == ["msg-0001", "msg-0002"]
    assert AgentMessage.from_dict(m2.to_dict()) == m2

    # Tampered hash must fail validation
    tampered = AgentMessage.from_dict({**m1.to_dict(), "sender": "attacker"})
    with pytest.raises(ProtocolViolationError):
        validate_message(tampered)

    # Blind isolation must block ground_truth keys to all blind agent prefixes
    for prefix in BLIND_AGENT_PREFIXES:
        recipient = f"{prefix}demo" if prefix.endswith(":") else prefix
        with pytest.raises(ProtocolViolationError):
            bus.emit(
                sender="orchestrator",
                recipient=recipient,
                performative="ASSIGN_REVIEW",
                payload_schema="bad.v1",
                payload={"nested": {"ground_truth": {"label": "reverted"}}},
            )

    summary = summarize_trace(reloaded)
    assert summary["total_messages"] == 2
    assert summary["total_tokens"] == 120
    assert summary["total_seconds"] == 1.25
    assert summary["by_performative"]["FINDING_REPORT"] == 1

    mermaid = export_mermaid_sequence(reloaded)
    assert mermaid.startswith("sequenceDiagram\n")
    assert "ASSIGN_REVIEW" in mermaid
    assert "FINDING_REPORT" in mermaid
    assert "120 tok" in mermaid


def _make_split_vote_llm(*, split: bool = True) -> CallableLLMProvider:
    def handler(prompt: str, _inst: str, schema: dict[str, Any], _model: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        req = set(schema.get("required") or [])
        if req == set(FINDER_SCHEMA["required"]):
            if payload["lens"] == "correctness_and_regression":
                return {
                    "lens": payload["lens"],
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "f1",
                            "severity": "blocking",
                            "category": "correctness",
                            "path": "calc.py",
                            "line": 2,
                            "summary": "Subtracts instead of adding",
                            "evidence": "+    return a - b",
                            "suggested_action": "Use a + b",
                        }
                    ],
                }
            return {"lens": payload["lens"], "no_issues": True, "findings": []}

        if req == set(VOTER_SCHEMA["required"]):
            v_idx = int(payload.get("voter_index", 0))
            cand = payload["candidate_findings"][0]
            if split and v_idx == 1:
                verdict = "reject"
                adj = "nit"
            else:
                verdict = "confirm"
                adj = "blocking"
            return {
                "votes": [
                    {
                        "finding_id": cand["id"],
                        "verdict": verdict,
                        "adjusted_severity": adj,
                        "reason": f"voter {v_idx} vote={verdict}",
                    }
                ]
            }

        return {
            "decision": "request_changes",
            "confidence": 0.9,
            "issues": [
                {
                    "path": "calc.py",
                    "line": 2,
                    "category": "correctness",
                    "summary": "Subtracts instead of adding",
                }
            ],
            "poc_patch": "",
            "poc_test_cmd": "",
        }

    return CallableLLMProvider(handler)


def test_hitl_disagreement_signoff_and_memory_distillation(tmp_path: Path) -> None:
    pkg = _make_pr_pkg(
        tmp_path,
        name="split",
        pr_number=301,
        label="request_changes",
        anchors=[ReviewAnchor(path="calc.py", line=2, summary="subtracts")],
    )
    llm = _make_split_vote_llm(split=True)

    # 1. Confirm blocking on split vote -> request_changes + HUMAN_INTERRUPT/DECISION on bus
    bus_confirm = MessageBus(trace_id="hitl-confirm")
    mem = PitfallMemoryStore(tmp_path / "mem")
    scripted_confirm = ScriptedHitlHandler(
        {
            HITL_DISAGREEMENT: HitlResponse(
                action="confirm_blocking",
                note="Arithmetic sign flip is a real regression.",
            )
        }
    )
    verdict_c, trace_c = review_pr_package_multi_agent(
        pkg,
        llm=llm,
        model="m1",
        review_depth="deep",
        voter_count=2,
        message_bus=bus_confirm,
        hitl_handler=scripted_confirm,
        hitl_memory=mem,
        task_id="split-task",
        pr_number=301,
    )
    assert verdict_c.decision == "request_changes"
    assert trace_c["hitl_events"][0]["action"] == "confirm_blocking"
    perfs = [m.performative for m in bus_confirm.messages]
    assert "HUMAN_INTERRUPT" in perfs
    assert "HUMAN_DECISION" in perfs
    facts = mem.load_snapshot()["facts"]
    assert len(facts) == 1
    assert any("human_hitl_disagreement_escalation" == f["kind"] for f in facts.values())

    # 2. Dismiss on split vote -> merge_ready
    scripted_dismiss = ScriptedHitlHandler(
        {HITL_DISAGREEMENT: HitlResponse(action="dismiss", note="False alarm")}
    )
    verdict_d, trace_d = review_pr_package_multi_agent(
        pkg,
        llm=llm,
        model="m1",
        review_depth="deep",
        voter_count=2,
        hitl_handler=scripted_dismiss,
        task_id="split-task",
    )
    assert verdict_d.decision == "merge_ready"
    assert trace_d["hitl_events"][0]["action"] == "dismiss"

    # 3. Unanimous blocking + PRE_BLOCK_SIGNOFF downgrade_merge_ready
    llm_unanimous = _make_split_vote_llm(split=False)
    bus_signoff = MessageBus(trace_id="hitl-signoff")
    scripted_signoff = ScriptedHitlHandler(
        {
            HITL_PRE_BLOCK_SIGNOFF: HitlResponse(
                action="downgrade_merge_ready",
                note="Intended behavior per team spec.",
            )
        }
    )
    verdict_s, trace_s = review_pr_package_multi_agent(
        pkg,
        llm=llm_unanimous,
        model="m1",
        review_depth="deep",
        voter_count=2,
        message_bus=bus_signoff,
        hitl_handler=scripted_signoff,
        hitl_signoff=True,
        hitl_memory=mem,
        task_id="signoff-task",
        pr_number=302,
    )
    assert verdict_s.decision == "merge_ready"
    assert trace_s["hitl_events"][0]["point"] == HITL_PRE_BLOCK_SIGNOFF
    assert bus_signoff.messages[-1].performative == "FINAL_VERDICT"
    assert bus_signoff.messages[-1].sender == "human"


def test_hitl_checkpoint_pause_and_resume(tmp_path: Path) -> None:
    pkg = _make_pr_pkg(tmp_path, name="ckpt", pr_number=401, label="request_changes")
    gt = json.loads((pkg / "ground_truth.json").read_text(encoding="utf-8"))
    tid = gt["task_id"]
    pkgs_dir = tmp_path / "pkgs"
    pkgs_dir.mkdir()
    atomic_write_json(
        pkgs_dir / "manifest.json",
        {
            "total": 1,
            "succeeded": 1,
            "failed": 0,
            "tasks": [
                {"task_id": tid, "repo": gt["repo"], "label": gt["label"], "status": "ok", "package_dir": str(pkg)}
            ],
        },
    )

    llm = _make_split_vote_llm(split=True)
    ckpt_dir = tmp_path / "ckpts"

    # Direct call raises HitlPauseException
    with pytest.raises(HitlPauseException) as exc_info:
        review_pr_package_multi_agent(
            pkg,
            llm=llm,
            model="m1",
            review_depth="deep",
            voter_count=2,
            hitl_handler=CheckpointHitlHandler(ckpt_dir),
            task_id=tid,
        )
    assert exc_info.value.checkpoint_path.is_file()

    # Batch eval catches HitlPauseException cleanly as waiting_human
    paused_rep = run_multi_agent_review_eval(
        pkgs_dir,
        llm=llm,
        model="m1",
        review_depth="deep",
        voter_count=2,
        hitl_handler=CheckpointHitlHandler(ckpt_dir),
    )
    assert paused_rep["tasks"][0]["status"] == "waiting_human"
    ckpt_path = Path(paused_rep["tasks"][0]["checkpoint"])

    # Save human decision and resume
    dec_path = save_hitl_decision(
        ckpt_path,
        HitlResponse(action="confirm_blocking", note="Verified manually"),
    )
    assert dec_path.is_file()

    resumed_rep = run_multi_agent_review_eval(
        pkgs_dir,
        llm=llm,
        model="m1",
        review_depth="deep",
        voter_count=2,
        hitl_handler=CheckpointHitlHandler(ckpt_dir),
        trace_dir=tmp_path / "traces",
    )
    assert resumed_rep["tasks"][0]["status"] == "ok"
    assert resumed_rep["tasks"][0]["grade"]["predicted_decision"] == "request_changes"
    assert (tmp_path / "traces" / f"{tid}.messages.jsonl").is_file()
    assert (tmp_path / "traces" / f"{tid}.mermaid.md").is_file()


def test_compare_reports_clean_split_and_live_compare(tmp_path: Path) -> None:
    pkg_clean = _make_pr_pkg(
        tmp_path,
        name="cmp_clean",
        pr_number=501,
        label="merge_ready",
        base_code="def f(x: int) -> int:\n    return x\n",
        head_code="def f(x: int) -> int:\n    return x + 1\n",
    )
    pkg_bug = _make_pr_pkg(
        tmp_path,
        name="cmp_bug",
        pr_number=502,
        label="request_changes",
        anchors=[ReviewAnchor(path="calc.py", line=2, summary="subtracts")],
    )
    tid_clean = json.loads((pkg_clean / "ground_truth.json").read_text(encoding="utf-8"))["task_id"]
    tid_bug = json.loads((pkg_bug / "ground_truth.json").read_text(encoding="utf-8"))["task_id"]

    pkgs_dir = tmp_path / "cmp_pkgs"
    pkgs_dir.mkdir()
    atomic_write_json(
        pkgs_dir / "manifest.json",
        {
            "total": 2,
            "succeeded": 2,
            "failed": 0,
            "tasks": [
                {"task_id": tid_clean, "repo": "pytest-dev/pytest", "label": "merge_ready", "status": "ok", "package_dir": str(pkg_clean)},
                {"task_id": tid_bug, "repo": "pytest-dev/pytest", "label": "request_changes", "status": "ok", "package_dir": str(pkg_bug)},
            ],
        },
    )
    arb_path = tmp_path / "arb.json"
    atomic_write_json(
        arb_path,
        {
            "tasks": [
                {"task_id": tid_clean, "score_eligible": True},
                {"task_id": tid_bug, "score_eligible": False},
            ]
        },
    )

    def handler(prompt: str, _inst: str, schema: dict[str, Any], _model: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        req = set(schema.get("required") or [])
        patch_text = payload.get("pr_patch_excerpt") or ""
        if req == set(FINDER_SCHEMA["required"]):
            if "return a - b" in patch_text and payload["lens"] == "correctness_and_regression":
                return {
                    "lens": payload["lens"],
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "b1",
                            "severity": "blocking",
                            "category": "correctness",
                            "path": "calc.py",
                            "line": 2,
                            "summary": "Subtracts instead of adds",
                            "evidence": "+    return a - b",
                            "suggested_action": "Fix",
                        }
                    ],
                }
            if "return x + 1" in patch_text and payload["lens"] == "architecture_and_performance":
                return {
                    "lens": payload["lens"],
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "fp1",
                            "severity": "blocking",
                            "category": "style",
                            "path": "calc.py",
                            "line": 2,
                            "summary": "Nitpick",
                            "evidence": "return x + 1",
                            "suggested_action": "Ignore",
                        }
                    ],
                }
            return {"lens": payload["lens"], "no_issues": True, "findings": []}
        if req == set(VOTER_SCHEMA["required"]):
            votes = []
            for c in payload["candidate_findings"]:
                if c["category"] == "style":
                    votes.append({"finding_id": c["id"], "verdict": "reject", "adjusted_severity": "nit", "reason": "nit"})
                else:
                    votes.append({"finding_id": c["id"], "verdict": "confirm", "adjusted_severity": "blocking", "reason": "bug"})
            return {"votes": votes}
        # Quick single-agent false-blocks clean PR, multi-agent synthesizer blocks bug PR
        if "confirmed_blocking" not in payload:
            if "return x + 1" in patch_text:
                return {"decision": "request_changes", "confidence": 0.7, "issues": [], "poc_patch": "", "poc_test_cmd": ""}
            return {"decision": "merge_ready", "confidence": 0.7, "issues": [], "poc_patch": "", "poc_test_cmd": ""}
        return {
            "decision": "request_changes",
            "confidence": 0.95,
            "issues": [{"path": "calc.py", "line": 2, "category": "correctness", "summary": "Subtracts"}],
            "poc_patch": "",
            "poc_test_cmd": "",
        }

    out_dir = tmp_path / "cmp_out"
    comp = run_single_vs_multi_compare(
        pkgs_dir,
        llm=CallableLLMProvider(handler),
        model="demo-m",
        multi_depth="deep",
        voter_count=2,
        arbitration_path=arb_path,
        verify_poc=False,
        out_dir=out_dir,
    )
    assert comp["head_to_head"]["multi_agent_wins"] == 2
    assert comp["subsets"]["all"]["delta"]["percentage_score"] > 0
    assert comp["subsets"]["clean"]["count"] == 1
    assert comp["subsets"]["clean"]["multi_agent"]["merge_ready_false_blocks"] == 0
    assert comp["subsets"]["clean"]["baseline"]["merge_ready_false_blocks"] == 1
    assert (out_dir / "comparison.json").is_file()
    md = (out_dir / "COMPARISON_REPORT.md").read_text(encoding="utf-8")
    assert "Arbitration-Clean Subset" in md
    assert "sequenceDiagram" in md

    # Direct compare_review_reports test with rendered markdown + pairs + bootstrap stats
    pairs = [{"before_task_id": tid_bug, "after_task_id": tid_clean}]
    comp2 = compare_review_reports(
        json.loads((out_dir / "single_agent.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "multi_agent.json").read_text(encoding="utf-8")),
        pairs=pairs,
    )
    sig = comp2["statistical_significance"]
    assert sig["n"] == 2
    assert sig["ci_95_low"] > 0
    assert 0.0 < sig["one_sided_p_value"] <= 1.0
    assert comp2["fix_pairs"]["multi_agent"]["ideal_discrimination"] == 1
    assert comp2["fix_pairs"]["multi_agent"]["pair_discrimination_rate"] == 100.0
    assert comp2["fix_pairs"]["baseline"]["ideal_discrimination"] == 0
    md2 = render_comparison_markdown(comp2)
    assert "Single-Agent vs Multi-Agent" in md2
    assert "Before/After-Fix Pair Discrimination" in md2
    assert "Statistical Significance" in md2


def test_cli_parses_protocol_hitl_and_compare_commands() -> None:
    parser = _build_parser()
    ns_eval = parser.parse_args(
        [
            "review-eval",
            "--model",
            "m1",
            "--mode",
            "multi-agent",
            "--trace-dir",
            "/tmp/traces",
            "--hitl",
            "checkpoint",
            "--hitl-signoff",
        ]
    )
    assert ns_eval.hitl == "checkpoint"
    assert ns_eval.hitl_signoff is True
    assert ns_eval.trace_dir == Path("/tmp/traces")

    ns_resume = parser.parse_args(
        [
            "review-resume",
            "--checkpoint",
            "/tmp/c.json",
            "--action",
            "confirm_blocking",
            "--note",
            "real bug",
            "--finding-id",
            "F1",
        ]
    )
    assert ns_resume.action == "confirm_blocking"
    assert ns_resume.finding_id == ["F1"]

    ns_trace = parser.parse_args(["review-trace", "--trace", "/tmp/t.messages.jsonl"])
    assert ns_trace.trace == Path("/tmp/t.messages.jsonl")

    ns_cmp = parser.parse_args(
        [
            "review-compare",
            "--baseline",
            "/tmp/b.json",
            "--multi-agent",
            "/tmp/m.json",
            "--arbitration",
            "/tmp/a.json",
            "--token-efficient",
        ]
    )
    assert ns_cmp.baseline == Path("/tmp/b.json")
    assert ns_cmp.multi_agent == Path("/tmp/m.json")
    assert ns_cmp.token_efficient is True

    ns_eval_te = parser.parse_args(
        ["review-eval", "--model", "m1", "--mode", "multi-agent", "--token-efficient"]
    )
    assert ns_eval_te.token_efficient is True


def test_token_efficient_gating_hunk_slicing_and_scoped_voters(tmp_path: Path) -> None:
    assert should_run_security_lens("+    return a + b\n", []) is False
    assert should_run_security_lens("+    subprocess.run(cmd)\n", []) is True
    assert should_run_security_lens("+x = 1\n", ["src/auth/login.py"]) is True

    long_content = "\n".join(f"line_{i} = {i}" for i in range(1, 301))
    sliced = slice_baseline_around_hunks(long_content, [(150, 152)], radius=10, max_chars=800)
    assert "line_150 = 150" in sliced
    assert "line_1 = 1" not in sliced
    assert len(sliced) <= 800

    full_patch = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
        "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-y=1\n+y=2\n"
    )
    scoped = slice_payload_for_findings(
        {
            "pr_patch_excerpt": full_patch,
            "baseline_files": {"a.py": "x = 1", "b.py": "y = 1"},
        },
        [{"path": "b.py", "summary": "bug in b"}],
    )
    assert "a.py" not in scoped["pr_patch_excerpt"]
    assert "b.py" in scoped["pr_patch_excerpt"]
    assert list(scoped["baseline_files"].keys()) == ["b.py"]

    # End-to-end check: token_efficient=True skips security_and_safety on non-security PR
    pkg = _make_pr_pkg(tmp_path, name="te_pkg", pr_number=601, label="request_changes")
    seen_lenses: list[str] = []
    seen_voter_patches: list[str] = []

    def handler(prompt: str, _inst: str, schema: dict[str, Any], _model: str) -> dict[str, Any]:
        payload = json.loads(prompt)
        req = set(schema.get("required") or [])
        if req == set(FINDER_SCHEMA["required"]):
            seen_lenses.append(payload["lens"])
            if payload["lens"] == "correctness_and_regression":
                return {
                    "lens": payload["lens"],
                    "no_issues": False,
                    "findings": [
                        {
                            "id": "f1",
                            "severity": "blocking",
                            "category": "correctness",
                            "path": "calc.py",
                            "line": 2,
                            "summary": "Subtracts",
                            "evidence": "- a - b",
                            "suggested_action": "Fix",
                        }
                    ],
                }
            return {"lens": payload["lens"], "no_issues": True, "findings": []}
        if req == set(VOTER_SCHEMA["required"]):
            seen_voter_patches.append(payload.get("pr_patch_excerpt", ""))
            return {
                "votes": [
                    {
                        "finding_id": c["id"],
                        "verdict": "confirm",
                        "adjusted_severity": "blocking",
                        "reason": "ok",
                    }
                    for c in payload["candidate_findings"]
                ]
            }
        return {
            "decision": "request_changes",
            "confidence": 0.9,
            "issues": [{"path": "calc.py", "line": 2, "category": "correctness", "summary": "Subtracts"}],
            "poc_patch": "",
            "poc_test_cmd": "",
        }

    verdict, trace = review_pr_package_multi_agent(
        pkg,
        llm=CallableLLMProvider(handler),
        model="m1",
        review_depth="deep",
        voter_count=2,
        token_efficient=True,
    )
    assert verdict.decision == "request_changes"
    assert "security_and_safety" not in seen_lenses
    assert len(seen_lenses) == 2
    assert trace["multi_agent"]["token_efficient"] is True
    assert trace["multi_agent"]["skipped_lenses"] == ["security_and_safety"]
    assert len(seen_voter_patches) == 2
