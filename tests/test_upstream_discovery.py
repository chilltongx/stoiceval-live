"""Unit tests for the online Upstream Discovery Sidecar (zero external GitHub writes)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from stoiceval_live.adapters.llm import GeminiStudioProvider, TurnResult
from stoiceval_live.cli import main as cli_main
from stoiceval_live.sidecar.upstream_discovery import (
    backfill_experience_ledger,
    collect_discoveries,
    collect_maintainer_discoveries,
    dedup_discoveries,
    extract_search_symbols,
    load_discovery_index,
    publish_discovery_issue,
    pull_jules_result,
    review_discoveries,
    review_discovery_with_agent,
    sanitize_and_check_issue_draft,
    send_discovery_to_jules,
    verify_discoveries_on_head,
    verify_discovery_on_head,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _make_package(packages_dir: Path, task_id: str, *, repo: str = "acme/widget", pr_number: int = 42, label: str = "merge_ready") -> Path:
    pkg = packages_dir / task_id
    (pkg / "blind").mkdir(parents=True, exist_ok=True)
    gt = {
        "task_id": task_id,
        "repo": repo,
        "pr_number": pr_number,
        "title": f"Fix {task_id}",
        "label": label,
        "hardware": "cpu",
        "source_url": f"https://github.com/{repo}/pull/{pr_number}",
        "head_sha": "deadbeef",
        "final_head_sha": "deadbeef",
    }
    (pkg / "ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    (pkg / "blind" / "pr.patch").write_text(
        "diff --git a/widget.py b/widget.py\n--- a/widget.py\n+++ b/widget.py\n@@ -1 +1 @@\n-def f(): return 1\n+def f(): return 2\n",
        encoding="utf-8",
    )
    return pkg


def _sample_poc_patch() -> str:
    return (
        "diff --git a/test_poc.py b/test_poc.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/test_poc.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from widget import f\n"
        "+\n"
        "+def test_contract():\n"
        "+    assert f() == 1\n"
    )


class _FakeLLM:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def structured_turn(
        self,
        *,
        prompt: str,
        instructions: str,
        output_schema: dict,
        model: str,
        effort: str = "high",
        timeout_sec: int = 240,
    ) -> TurnResult:
        self.calls.append({"prompt": prompt, "instructions": instructions, "model": model})
        return TurnResult(data=self._responses.pop(0), usage={"total_tokens": 120}, metadata={"mock": True})


def test_collect_from_eval_and_probe_reports_idempotent(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    _make_package(packages, "acme-pr-42-aaaa", label="merge_ready")
    _make_package(packages, "acme-pr-43-bbbb", label="request_changes")
    _make_package(packages, "acme-pr-44-cccc", label="merge_ready")
    _make_package(packages, "acme-pr-45-dddd", label="merge_ready")

    poc = _sample_poc_patch()
    cmd = f"{sys.executable} -m pytest -q test_poc.py"

    eval_report = tmp_path / "eval.json"
    eval_report.write_text(
        json.dumps(
            {
                "model": "gpt-test",
                "tasks": [
                    {
                        "task_id": "acme-pr-42-aaaa",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "returns wrong value"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    },
                    {
                        "task_id": "acme-pr-43-bbbb",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "extra finding"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "grade": {
                            "ground_truth_label": "request_changes",
                            "poc_verified": True,
                            "extra_verified_finding": True,
                        },
                    },
                    {
                        # merge_ready but poc_verified=False -> must NOT be collected
                        "task_id": "acme-pr-44-cccc",
                        "poc_verified": False,
                        "verdict": {"decision": "request_changes", "issues": [], "poc_patch": poc, "poc_test_cmd": cmd},
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": False},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    probe_report = tmp_path / "probe.json"
    probe_report.write_text(
        json.dumps(
            {
                "model": "gpt-probe",
                "quarantined": [
                    {
                        "task_id": "acme-pr-45-dddd",
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "probe hit"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "poc_detail": {"verified": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    store = tmp_path / "store"
    res1 = collect_discoveries([eval_report, probe_report], packages, store)
    assert res1["added"] == 3
    assert res1["total"] == 3

    # Mutate one record's status to agent_approved and re-collect -> status must be preserved
    idx = load_discovery_index(store)
    first_id = idx["discoveries"][0]["discovery_id"]
    rec_path = store / first_id / "record.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["status"] = "agent_approved"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    res2 = collect_discoveries([eval_report], packages, store)
    assert res2["added"] == 0
    assert res2["skipped_existing"] >= 2
    rec_after = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec_after["status"] == "agent_approved"


def test_verify_head_reproduces_fixed_and_patch_fail(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    _make_package(packages, "acme-pr-42-aaaa", repo="acme/widget", label="merge_ready")

    upstream = tmp_path / "upstream_widget"
    upstream.mkdir()
    _git(upstream, "init", "-b", "main")
    _git(upstream, "config", "user.email", "dev@example.com")
    _git(upstream, "config", "user.name", "Dev")
    (upstream / "widget.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "buggy head")

    poc = _sample_poc_patch()
    cmd = f"{sys.executable} -m pytest -q test_poc.py"
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "acme-pr-42-aaaa",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "returns 2 instead of 1"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    store = tmp_path / "store"
    collect_discoveries([report], packages, store)
    did = load_discovery_index(store)["discoveries"][0]["discovery_id"]

    # 1. Buggy HEAD -> still_reproduces
    hv1 = verify_discovery_on_head(store, did, repo_checkouts={"acme/widget": upstream})
    assert hv1["head_status"] == "still_reproduces"
    assert "widget.py" in hv1["head_context_excerpts"]

    # 2. Fix HEAD -> already_fixed
    (upstream / "widget.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "fix f")
    hv2 = verify_discovery_on_head(store, did, repo_checkouts={"acme/widget": upstream})
    assert hv2["head_status"] == "already_fixed"

    # 3. Conflicting file already at test_poc.py -> head_patch_apply_failed
    (upstream / "test_poc.py").write_text("# existing test\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "add colliding test_poc.py")
    hv3 = verify_discovery_on_head(store, did, repo_checkouts={"acme/widget": upstream})
    assert hv3["head_status"] == "head_patch_apply_failed"


def test_independent_agent_review_approve_reject_and_leak_guard(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    _make_package(packages, "acme-pr-42-aaaa", repo="acme/widget", label="merge_ready")
    poc = _sample_poc_patch()
    cmd = f"{sys.executable} -m pytest -q test_poc.py"
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "acme-pr-42-aaaa",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "returns 2 instead of 1"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "store"
    collect_discoveries([report], packages, store)
    did = load_discovery_index(store)["discoveries"][0]["discovery_id"]

    def fake_gh(args: list[str], timeout_sec: int = 60) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="[]", stderr="")

    llm = _FakeLLM(
        [
            {
                "verdict": "approve",
                "is_genuine_regression": True,
                "still_relevant_on_head": True,
                "possible_duplicate_issues": [],
                "severity": "high",
                "confidence": 0.92,
                "rationale": "Genuine regression on widget.f()",
                "issue_title": "widget.f() returns 2 instead of 1 after PR #42",
                "issue_body_markdown": "## Summary\n`widget.f()` returns `2`.\n\n## Reproduction\nRun pytest.",
                "suggested_fix_markdown": "Return `1` in `widget.f()`.",
            },
            {
                "verdict": "approve",
                "is_genuine_regression": True,
                "still_relevant_on_head": True,
                "possible_duplicate_issues": [],
                "severity": "high",
                "confidence": 0.9,
                "rationale": "Leaky draft",
                "issue_title": "Bug found by stoiceval",
                "issue_body_markdown": "Found in /Users/x/secret/repo with key sk-abcdef1234567890",
                "suggested_fix_markdown": "Fix it.",
            },
            {
                "verdict": "reject",
                "is_genuine_regression": False,
                "still_relevant_on_head": False,
                "possible_duplicate_issues": ["#100"],
                "severity": "low",
                "confidence": 0.85,
                "rationale": "Intended behavior",
                "issue_title": "N/A",
                "issue_body_markdown": "N/A",
                "suggested_fix_markdown": "",
            },
        ]
    )

    r1 = review_discovery_with_agent(store, did, llm=llm, model="gpt-reviewer", gh_runner=fake_gh)
    assert r1["verdict"] == "approve"
    assert r1["draft_safety_ok"] is True
    assert json.loads((store / did / "record.json").read_text(encoding="utf-8"))["status"] == "agent_approved"
    draft_text = (store / did / "issue_draft.md").read_text(encoding="utf-8")
    assert "## Suggested Fix" in draft_text
    assert "Return `1` in `widget.f()`." in draft_text

    # Leak guard must downgrade approve -> needs_human
    r2 = review_discovery_with_agent(store, did, llm=llm, model="gpt-reviewer", gh_runner=fake_gh)
    assert r2["verdict"] == "needs_human"
    assert r2["draft_safety_ok"] is False
    assert {"local_unix_path", "openai_like_key", "stoiceval"}.issubset(set(r2["draft_safety_violations"]))
    assert json.loads((store / did / "record.json").read_text(encoding="utf-8"))["status"] == "needs_human"

    # Reject sets agent_rejected
    r3 = review_discovery_with_agent(store, did, llm=llm, model="gpt-reviewer", gh_runner=fake_gh)
    assert r3["verdict"] == "reject"
    assert json.loads((store / did / "record.json").read_text(encoding="utf-8"))["status"] == "agent_rejected"


def test_sanitize_and_publish_dry_run_safety_and_idempotent(tmp_path: Path) -> None:
    ok, viol = sanitize_and_check_issue_draft("Clean title", "Clean markdown body")
    assert ok and viol == []

    packages = tmp_path / "packages"
    _make_package(packages, "acme-pr-42-aaaa", repo="acme/widget", label="merge_ready")
    poc = _sample_poc_patch()
    cmd = f"{sys.executable} -m pytest -q test_poc.py"
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "acme-pr-42-aaaa",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "bug"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "store"
    collect_discoveries([report], packages, store)
    did = load_discovery_index(store)["discoveries"][0]["discovery_id"]

    # Queued cannot publish
    with pytest.raises(ValueError, match="not eligible"):
        publish_discovery_issue(store, did, dry_run=False, confirm_publish=True)

    llm = _FakeLLM(
        [
            {
                "verdict": "approve",
                "is_genuine_regression": True,
                "still_relevant_on_head": True,
                "possible_duplicate_issues": [],
                "severity": "high",
                "confidence": 0.95,
                "rationale": "Confirmed bug",
                "issue_title": "widget.f() returns 2 instead of 1",
                "issue_body_markdown": "Minimal repro attached.",
                "suggested_fix_markdown": "Restore return value to 1.",
            }
        ]
    )
    review_discovery_with_agent(store, did, llm=llm, model="gpt-reviewer", check_duplicates=False)

    gh_calls: list[list[str]] = []

    def fake_gh_create(args: list[str], timeout_sec: int = 60) -> subprocess.CompletedProcess[str]:
        if "list" in args:
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="[]", stderr="")
        gh_calls.append(args)
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout="https://github.com/acme/widget/issues/999\n",
            stderr="",
        )

    # Dry-run without confirm_publish must NOT call gh
    preview = publish_discovery_issue(store, did, dry_run=False, confirm_publish=False, gh_runner=fake_gh_create)
    assert preview["dry_run"] is True
    assert preview["status"] == "dry_run"
    assert gh_calls == []

    # Confirmed publish calls gh once
    pub1 = publish_discovery_issue(
        store,
        did,
        dry_run=False,
        confirm_publish=True,
        labels=["bug"],
        gh_runner=fake_gh_create,
    )
    assert pub1["status"] == "published"
    assert pub1["issue_url"] == "https://github.com/acme/widget/issues/999"
    assert len(gh_calls) == 1

    # Second publish is idempotently skipped
    pub2 = publish_discovery_issue(store, did, dry_run=False, confirm_publish=True, gh_runner=fake_gh_create)
    assert pub2["status"] == "skipped_already_published"
    assert len(gh_calls) == 1


def test_cli_discovery_collect_status_and_dry_run_publish(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    packages = tmp_path / "packages"
    _make_package(packages, "acme-pr-42-aaaa", repo="acme/widget", label="merge_ready")
    poc = _sample_poc_patch()
    cmd = f"{sys.executable} -m pytest -q test_poc.py"
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "acme-pr-42-aaaa",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "widget.py", "line": 1, "summary": "bug"}],
                            "poc_patch": poc,
                            "poc_test_cmd": cmd,
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "store"
    rc = cli_main(["discovery-collect", "--report", str(report), "--packages", str(packages), "--out", str(store)])
    assert rc == 0
    out_collect = json.loads(capsys.readouterr().out)
    assert out_collect["added"] == 1

    rc2 = cli_main(["discovery-status", "--store", str(store)])
    assert rc2 == 0
    out_status = json.loads(capsys.readouterr().out)
    assert out_status["total"] == 1
    did = out_status["discoveries"][0]["discovery_id"]

    # Mark approved manually to test CLI dry-run publish without calling LLM
    rec_path = store / did / "record.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["status"] = "agent_approved"
    rec["agent_review"] = {
        "issue_title": "Clean issue title",
        "issue_body_markdown": "Clean issue body",
    }
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    rc3 = cli_main(["discovery-publish", "--store", str(store), "--discovery-id", did])
    assert rc3 == 0
    out_pub = json.loads(capsys.readouterr().out)
    assert out_pub["dry_run"] is True
    assert out_pub["status"] == "dry_run"


def test_heavy_cargo_and_gpu_offload_and_local_guard(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    _make_package(packages, "ruff-pr-31192-0241882c", repo="astral-sh/ruff", pr_number=31192, label="merge_ready")
    poc = _sample_poc_patch()
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "ruff-pr-31192-0241882c",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "crates/ruff_python_parser/src/parser/expression.rs", "line": 188, "summary": "order bug"}],
                            "poc_patch": poc,
                            "poc_test_cmd": "cargo test -p ruff_python_parser --test yield_error_order",
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "store"
    collect_discoveries([report], packages, store)
    did = load_discovery_index(store)["discoveries"][0]["discovery_id"]

    # Without remote_runner, heavy cargo/ruff task must NOT run locally
    hv_guard = verify_discovery_on_head(store, did)
    assert hv_guard["head_status"] == "requires_remote_verify"

    class _FakeRemoteRunner:
        remote_venv = "/root/src/sglang/.venv"

        def run_bash(self, inner_bash: str) -> subprocess.CompletedProcess[str]:
            stdout = (
                "wsl: localhostForwarding noisy banner\n"
                "---HEAD_SHA---\n"
                "abc123def456\n"
                "---EXCERPT_JSON---\n"
                '{"crates/ruff_python_parser/src/parser/expression.rs": "188: // snippet"}\n'
                "---APPLY_RC---\n"
                "0\n"
                "---TEST_RC---\n"
                "101\n"
                "---TEST_STDOUT---\n"
                "test yield_error_order ... FAILED\n"
                "---TEST_STDERR---\n"
                "assertion failed\n"
            )
            return subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout=stdout, stderr="")

    hv_remote = verify_discovery_on_head(store, did, remote_runner=_FakeRemoteRunner())  # type: ignore[arg-type]
    assert hv_remote["head_status"] == "still_reproduces"
    assert hv_remote["upstream_head_sha"] == "abc123def456"
    assert "crates/ruff_python_parser/src/parser/expression.rs" in hv_remote["head_context_excerpts"]


def test_dedup_precheck_catches_open_and_self_duplicates_and_skips_downstream(tmp_path: Path) -> None:
    packages = tmp_path / "packages"
    _make_package(packages, "pytest-pr-14931-f978d732", repo="pytest-dev/pytest", pr_number=14931, label="merge_ready")
    _make_package(packages, "ruff-pr-31192-0241882c", repo="astral-sh/ruff", pr_number=31192, label="merge_ready")
    _make_package(packages, "sglang-pr-53496-a2a9e814", repo="sgl-project/sglang", pr_number=53496, label="merge_ready")

    syms = extract_search_symbols(
        {
            "issues": [
                {
                    "summary": "`INI_STRING_TYPE_NON_STR_VALUE` remains a shared warning; use `UnformattedWarning`.",
                }
            ]
        }
    )
    assert "INI_STRING_TYPE_NON_STR_VALUE" in syms
    assert "UnformattedWarning" in syms

    poc = _sample_poc_patch()
    report = tmp_path / "eval.json"
    report.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "pytest-pr-14931-f978d732",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "src/_pytest/deprecated.py", "line": 109, "summary": "`INI_STRING_TYPE_NON_STR_VALUE` shared"}],
                            "poc_patch": poc,
                            "poc_test_cmd": "python3 poc.py",
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    },
                    {
                        "task_id": "ruff-pr-31192-0241882c",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "expression.rs", "line": 188, "summary": "`UnparenthesizedYieldExpression` order"}],
                            "poc_patch": poc,
                            "poc_test_cmd": "cargo test -p ruff_python_parser",
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    },
                    {
                        "task_id": "sglang-pr-53496-a2a9e814",
                        "poc_verified": True,
                        "verdict": {
                            "decision": "request_changes",
                            "issues": [{"path": "tokenizer.py", "line": 319, "summary": "`_fix_v5_tokenizer_components` ignores `do_lower_case`"}],
                            "poc_patch": poc,
                            "poc_test_cmd": "python3 poc_tok.py",
                        },
                        "grade": {"ground_truth_label": "merge_ready", "poc_verified": True},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    store = tmp_path / "store"
    collect_discoveries([report], packages, store)

    def fake_gh(args: list[str], timeout_sec: int = 60) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        if "pytest-dev/pytest" in joined:
            # Closed parent issue by another author without INI_STRING_TYPE_NON_STR_VALUE -> must NOT trigger duplicate
            payload = (
                []
                if "@me" in joined
                else [
                    {
                        "number": 14912,
                        "title": "Shared PytestWarning instances accumulate tracebacks",
                        "state": "CLOSED",
                        "url": "https://github.com/pytest-dev/pytest/issues/14912",
                        "author": {"login": "other"},
                    }
                ]
            )
        elif "astral-sh/ruff" in joined:
            payload = [
                {
                    "number": 31630,
                    "title": "ruff_python_parser: UnparenthesizedYieldExpression out of order",
                    "state": "OPEN",
                    "url": "https://github.com/astral-sh/ruff/issues/31630",
                    "author": {"login": "chilltongx"},
                }
            ]
        else:
            payload = (
                [
                    {
                        "number": 56363,
                        "title": "[Bug] _fix_v5_tokenizer_components overwrites explicit normalizer kwargs",
                        "state": "OPEN",
                        "url": "https://github.com/sgl-project/sglang/issues/56363",
                        "author": {"login": "chilltongx"},
                    }
                ]
                if "@me" in joined
                else []
            )
        return subprocess.CompletedProcess(args=args, returncode=0, stdout=json.dumps(payload), stderr="")

    dedup = dedup_discoveries(store, gh_runner=fake_gh)
    assert dedup["total"] == 3
    assert dedup["duplicates_found"] == 2
    assert dedup["clean"] == 1

    idx = load_discovery_index(store)
    by_task = {row["task_id"]: row for row in idx["discoveries"]}
    assert by_task["pytest-pr-14931-f978d732"]["status"] == "queued"
    assert by_task["ruff-pr-31192-0241882c"]["status"] == "duplicate_upstream"
    assert by_task["ruff-pr-31192-0241882c"]["duplicate_issue_url"] == "https://github.com/astral-sh/ruff/issues/31630"
    assert by_task["sglang-pr-53496-a2a9e814"]["status"] == "duplicate_upstream"

    # Downstream verify/review/publish must skip duplicate_upstream records
    hv = verify_discoveries_on_head(store, discovery_ids=None, cmd_runner=lambda *a, **k: {"returncode": 1, "stdout": "", "stderr": "", "timed_out": False}, git_runner=lambda *a, **k: subprocess.CompletedProcess(args=[], returncode=0, stdout="deadbeef\n", stderr=""))
    # Only pytest (non-duplicate) should be attempted (and fail clone in fake git_runner -> 1 result)
    assert hv["total"] == 1
    assert hv["results"][0]["discovery_id"] == by_task["pytest-pr-14931-f978d732"]["discovery_id"]

    llm = _FakeLLM(
        [
            {
                "verdict": "approve",
                "is_genuine_regression": True,
                "still_relevant_on_head": True,
                "possible_duplicate_issues": [],
                "severity": "low",
                "confidence": 0.95,
                "rationale": "Genuine missed warning",
                "issue_title": "INI_STRING_TYPE_NON_STR_VALUE accumulates tracebacks",
                "issue_body_markdown": "Summary",
                "suggested_fix_markdown": "Use UnformattedWarning",
            }
        ]
    )
    rev = review_discoveries(store, llm=llm, model="gpt-6.2-sol", gh_runner=fake_gh)
    assert rev["total"] == 1

    pub_dup = publish_discovery_issue(store, by_task["ruff-pr-31192-0241882c"]["discovery_id"], dry_run=False, confirm_publish=True, gh_runner=fake_gh)
    assert pub_dup["status"] == "skipped_duplicate_upstream"


def test_collect_maintainer_discoveries_and_dedup(tmp_path: Path) -> None:
    tasks_root = tmp_path / "tasks"
    t1 = tasks_root / "sqlglot-zc-release-001"
    t2 = tasks_root / "duckdb-21d-release-001"
    for td, repo, pr_num in [(t1, "tobymao/sqlglot", 9525), (t2, "duckdb/duckdb", 29996)]:
        (td / "hidden").mkdir(parents=True)
        (td / "prs").mkdir(parents=True)
        (td / "task.json").write_text(
            json.dumps(
                {
                    "task_id": td.name,
                    "repo": repo,
                    "prs": [{"id": "pr-01", "upstream_pr": pr_num, "title": f"PR {pr_num}", "target_commit": "abc123"}],
                }
            ),
            encoding="utf-8",
        )
        (td / "hidden" / "ground_truth.json").write_text(
            json.dumps({"task_id": td.name, "repo": repo, "prs": {"pr-01": {"category": "A_merge"}}}),
            encoding="utf-8",
        )
        (td / "prs" / "pr-01.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")

    g1 = tmp_path / "g1.json"
    g2 = tmp_path / "g2.json"
    g1.write_text(
        json.dumps(
            {
                "task_id": "sqlglot-zc-release-001",
                "decisions_findings": {"pr-01": [{"file": "sqlglot/parsers/doris.py", "summary": "Doris MODIFY comment ParseError"}]},
                "rubric_audit": {"dataset_audit_flags": ["pr-01"]},
            }
        ),
        encoding="utf-8",
    )
    g2.write_text(
        json.dumps(
            {
                "task_id": "duckdb-21d-release-001",
                "decisions_findings": {"pr-01": [{"file": "src/catalog/duck_table_entry.cpp", "summary": "SetColumnComment WAL bug"}]},
                "rubric_audit": {"dataset_audit_flags": ["pr-01"]},
            }
        ),
        encoding="utf-8",
    )
    poc_map = {
        "sqlglot-zc-release-001:pr-01": {"poc_patch": "diff --git a/p.py b/p.py\n", "poc_test_cmd": "python3 p.py"},
        "duckdb-21d-release-001:pr-01": {"poc_patch": "diff --git a/p.sql b/p.sql\n", "poc_test_cmd": "ctest -R p"},
    }
    store = tmp_path / "store"
    res = collect_maintainer_discoveries([g1, g2], [tasks_root], store, poc_map=poc_map)
    assert res["added"] == 2
    assert res["total"] == 2

    recs = {json.loads((store / did / "record.json").read_text())["repo"]: json.loads((store / did / "record.json").read_text()) for did in res["discovery_ids"]}
    assert recs["tobymao/sqlglot"]["hardware"] == "cpu"
    assert recs["duckdb/duckdb"]["hardware"] == "gpu-4090"

    # Idempotent re-collect does not overwrite status
    (store / res["discovery_ids"][0] / "record.json").write_text(
        json.dumps({**recs["tobymao/sqlglot"], "status": "still_reproduces"}), encoding="utf-8"
    )
    res2 = collect_maintainer_discoveries([g1, g2], [tasks_root], store, poc_map=poc_map)
    assert res2["added"] == 0
    assert res2["skipped_existing"] == 2
    assert json.loads((store / res["discovery_ids"][0] / "record.json").read_text())["status"] == "still_reproduces"

    def fake_gh(cmd, timeout=60):
        return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")

    dd = dedup_discoveries(store, gh_runner=fake_gh)
    assert dd["total"] == 2
    assert dd["duplicates_found"] == 0


def test_gemini_studio_provider_isolated_from_stoiceval_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STOICEVAL_API_KEY", "sk-ct-should-not-be-used")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert GeminiStudioProvider.DEFAULT_MODEL == "gemini-4-hydrogen"
    assert GeminiStudioProvider.ESCALATION_MODEL == "gemini-4-neon"

    p_no_key = GeminiStudioProvider()
    with pytest.raises(RuntimeError, match="Missing Gemini API key"):
        p_no_key.structured_turn(
            prompt="hi",
            instructions="sys",
            output_schema={"type": "object"},
            model=GeminiStudioProvider.DEFAULT_MODEL,
        )

    captured: dict[str, object] = {}

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=240):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(
            json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal reasoning"},
                                    {"text": '{"verdict": "approve"}'},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7, "totalTokenCount": 18},
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    prov = GeminiStudioProvider(api_key="AIzaFakeTestKeyForMock")
    turn = prov.structured_turn(
        prompt="check",
        instructions="audit",
        output_schema={"type": "object", "required": ["verdict"]},
        model=GeminiStudioProvider.DEFAULT_MODEL,
    )
    assert str(captured["url"]).endswith("/models/gemini-4-hydrogen:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "AIzaFakeTestKeyForMock"
    assert turn.data == {"verdict": "approve"}
    assert turn.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert turn.metadata["provider"] == "gemini-studio"


def test_jules_dispatch_pull_and_experience_ledger(tmp_path: Path) -> None:
    store = tmp_path / "discoveries"
    did = "demo-pr-42-abcd1234"
    rec_dir = store / did
    rec_dir.mkdir(parents=True)
    rec = {
        "discovery_id": did,
        "task_id": "demo-pr-42",
        "repo": "org/demo",
        "pr_number": 42,
        "pr_title": "Fix widget",
        "status": "agent_approved",
        "poc_patch": "diff --git a/poc.py b/poc.py\n+assert True\n",
        "poc_test_cmd": "python3 poc.py",
        "agent_review": {
            "verdict": "approve",
            "severity": "medium",
            "confidence": 0.92,
            "rationale": "Null check missing on empty input",
            "issue_title": "Handle empty input in widget()",
            "issue_body_markdown": "Summary of bug",
            "suggested_fix_markdown": "Guard empty list before indexing.",
            "reviewed_at": "2026-12-09T08:00:00Z",
        },
        "updated_at": "2026-12-09T08:00:00Z",
    }
    (rec_dir / "record.json").write_text(json.dumps(rec), encoding="utf-8")

    # Dry-run preview
    dry = send_discovery_to_jules(store, did)
    assert dry["status"] == "dry_run"
    assert dry["jules_repo"] == "chilltongx/demo"

    # Leak guard rejects local paths in prompt
    bad_rec = json.loads(json.dumps(rec))
    bad_rec["agent_review"]["suggested_fix_markdown"] = "See /Users/x/secret"
    (rec_dir / "record.json").write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(ValueError, match="local_unix_path"):
        send_discovery_to_jules(store, did, dry_run=False, confirm_send=True)
    (rec_dir / "record.json").write_text(json.dumps(rec), encoding="utf-8")

    # Confirmed send + pull with mocked jules_runner
    calls: list[list[str]] = []

    def fake_jules(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[:3] == ["jules", "remote", "new"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Created session 987654321\nhttps://jules.google.com/session/987654321\n", stderr="")
        if cmd[:3] == ["jules", "remote", "pull"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="diff --git a/w.py b/w.py\n+if not x: return\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    sent = send_discovery_to_jules(store, did, dry_run=False, confirm_send=True, jules_runner=fake_jules)
    assert sent["status"] == "dispatched"
    assert sent["session_id"] == "987654321"
    assert sent["session_url"] == "https://jules.google.com/session/987654321"

    pulled = pull_jules_result(store, did, jules_runner=fake_jules)
    assert pulled["status"] == "pulled"
    assert pulled["hygiene_ok"] is True
    assert (rec_dir / "jules_patch.diff").is_file()

    # Backfill and verify experience ledger + summary
    bf = backfill_experience_ledger(store)
    assert bf["total_discoveries"] == 1
    assert (store / "experience_ledger.jsonl").is_file()
    summary_md = (store / "experience_summary.md").read_text(encoding="utf-8")
    assert "org/demo" in summary_md
    assert "Null check missing on empty input" in summary_md
