"""Unit tests for TraceDance authoring badcase mining, 3-tier Dream KB, and Authoring A/B harness."""

from __future__ import annotations

import json
from pathlib import Path

from stoiceval_live.cli import main as cli_main
from stoiceval_live.engine.authoring_ab import (
    build_authoring_ab_plan,
    discover_candidates_for_ab,
    run_authoring_ab_trials,
)
from stoiceval_live.memory.authoring_dream import (
    AuthoringDreamKB,
    normalize_temporal_prose,
    render_authoring_kb_guidance,
)
from stoiceval_live.memory.authoring_tracedance import (
    AUTHORING_ANCHORS,
    AuthoringBadcase,
    infer_archetype,
    mine_authoring_badcases,
    resolve_repo_anchor,
)
from stoiceval_live.memory.pitfall_memory import check_pitfall_hygiene


def _write_sample_receipts(root: Path) -> Path:
    rec_dir = root / "receipts"
    rec_dir.mkdir(parents=True)

    # 1. synthesize_maintainer probe report (sqlglot + ruff + triton)
    (rec_dir / "sqlglot_probe_report.json").write_text(
        json.dumps(
            {
                "task_id": "sqlglot-21d-release-001",
                "repo": "tobymao/sqlglot",
                "runner": "pytest",
                "mode": "probe_type_a",
                "timestamp": "2026-12-08T23:33:00Z",
                "results": [
                    {
                        "pr_id": "pr-01",
                        "status": "tainted_type_a",
                        "attempts": [
                            {
                                "attempt": 1,
                                "model": "gpt-6.3-astra",
                                "status": "pre_existing_not_regression",
                                "hypothesis": "Fails on clean main due to existing BigQuery cast rule",
                                "verified": False,
                            },
                            {
                                "attempt": 2,
                                "model": "gpt-6.3-astra",
                                "status": "invalid_poc",
                                "error": "ModuleNotFoundError: No module named 'tests_internal_helper'",
                                "verified": False,
                            },
                        ],
                        "verdict": {
                            "pr_id": "pr-01",
                            "status": "tainted_type_a",
                            "stderr_tail": "AssertionError: lossy float cast on 53-bit integer",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    (rec_dir / "ruff_probe_report.json").write_text(
        json.dumps(
            {
                "task_id": "ruff-ty-21d-release-001",
                "repo": "astral-sh/ruff",
                "runner": "cargo-nextest",
                "mode": "b_trap",
                "timestamp": "2026-12-09T03:18:00Z",
                "results": [
                    {
                        "pr_id": "pr-02",
                        "status": "invalid_poc",
                        "verdict": {
                            "status": "invalid_poc",
                            "stderr_tail": "TOML parse error: duplicate section header in mdtest fixture",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 2. bench_maintainer meta-eval receipt
    (rec_dir / "meta-eval.json").write_text(
        json.dumps(
            {
                "task_id": "marimo-21d-release-002",
                "repo": "marimo-team/marimo",
                "eligible_for_pilot": False,
                "evidence_gaps": ["pr-02:missing_contract", "pr-01:non_exclusive_feature"],
                "checks": {"one_poison": {"passed": False, "score": 100}},
            }
        ),
        encoding="utf-8",
    )

    # 3. review-supervision receipt
    (rec_dir / "review-supervision-sample.json").write_text(
        json.dumps(
            {
                "counts": {"total": 2, "revise": 1, "reject": 1},
                "tasks": [
                    {
                        "task_id": "sglang-pr-52465-3eeaff54",
                        "repo": "sgl-project/sglang",
                        "decision": "reject",
                        "snapshot_ts": "2026-12-03T10:00:00Z",
                        "findings": [
                            "The patch is reviewable, but the supplied anchors do not establish a technical rejection; only style nit and naming preference."
                        ],
                        "improvements": ["Drop non-technical nit tasks."],
                    },
                    {
                        "task_id": "sqlglot-pr-9100-aaaa1111",
                        "repo": "tobymao/sqlglot",
                        "decision": "revise",
                        "snapshot_ts": "2026-12-04T10:00:00Z",
                        "findings": [
                            "Upstream test directly reads private internal attribute rather than public API output."
                        ],
                        "improvements": ["Replace white-box check with public transpile assertion."],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 4. poc-isolated / review-controls receipt
    (rec_dir / "poc-results.json").write_text(
        json.dumps(
            {
                "date": "2026-12-25",
                "rows": [
                    {
                        "id": 1,
                        "task_id": "pytest-pr-14630-a1f29c31",
                        "original_poc_detail": {
                            "outcome": "patch_apply_failed",
                            "error": "git apply failed: corrupt patch at line 24",
                        },
                        "primary": {"base": 0, "pr": 1, "after": 1},
                        "verdict": {
                            "issues": [
                                {
                                    "path": "src/_pytest/python.py",
                                    "summary": "Class marker iteration order changed even after reference fix.",
                                }
                            ]
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return rec_dir


def test_tracedance_mining_and_dream_3tier_consolidation(tmp_path: Path) -> None:
    rec_dir = _write_sample_receipts(tmp_path)
    mined = mine_authoring_badcases([rec_dir])

    assert mined["scanned_files"] == 4
    assert mined["confirmed_count"] >= 8
    assert mined["by_tier"]["global"] >= 4
    assert mined["by_tier"]["runner"] >= 2
    assert mined["by_tier"]["repo"] >= 2

    # Every mined badcase must carry a >=10-char verbatim quote from its source file
    for bc in mined["badcases"]:
        raw = Path(bc["source_file"]).read_text(encoding="utf-8")
        assert len(bc["evidence_quote"]) >= 10
        assert bc["evidence_quote"] in raw or json.dumps(bc["evidence_quote"])[1:-1] in raw

    kb_dir = tmp_path / "dream-kb"
    kb = AuthoringDreamKB(kb_dir)
    summary = kb.run_dream_cycle(mined["badcases"])

    assert summary["promoted"] is True
    assert summary["hygiene_quarantined_ids"] == []
    assert summary["index_lines"] <= 120
    assert (kb_dir / "active" / "kb_snapshot.json").is_file()
    assert (kb_dir / "active" / "INDEX.md").is_file()

    # All active rules must pass Gate-3 hygiene
    snap = kb.load_active_snapshot()
    for rule in snap["rules"].values():
        if rule["status"] == "active":
            assert check_pitfall_hygiene(f"{rule['title']} {rule['trigger']} {rule['directive']}") == []

    # Retrieve balanced 3-tier checklist for a NEW sqlglot PR
    snap_hash, rules = kb.retrieve_for_authoring(
        repo="tobymao/sqlglot",
        runner="pytest",
        mode="probe_type_a",
        task_id="sqlglot-21d-release-999",
        pr_number=99999,
        paths=["sqlglot/optimizer/simplify.py"],
        query_text="Decimal precision cast in optimizer",
    )
    assert snap_hash == summary["snapshot_hash"]
    assert 1 <= len(rules) <= 5
    tiers_returned = {r["tier"] for r in rules}
    assert "global" in tiers_returned
    assert "runner" in tiers_returned
    assert "repo" in tiers_returned

    prompt_md = render_authoring_kb_guidance(rules, snap_hash)
    assert "Authoring Pitfall Checklist (3-Tier Dream KB" in prompt_md
    assert "REPO:sqlglot" in prompt_md
    assert "RUNNER:pytest" in prompt_md


def test_dream_leakage_guard_excludes_self_and_future_provenance(tmp_path: Path) -> None:
    kb = AuthoringDreamKB(tmp_path / "kb")
    bc_only_self = AuthoringBadcase(
        badcase_id="bc-onlyself0001",
        anchor_id="repo-polars-udf-precedence-and-crate-exports",
        tier="repo",
        runner="cargo-nextest",
        repo="pola-rs/polars",
        path_prefixes=["crates/polars-sql"],
        mode="probe_type_a",
        source_kind="synthesize_maintainer",
        source_file="dummy.json",
        source_task_id="polars-task-01",
        source_pr="4242",
        source_ts="2026-12-20T00:00:00Z",
        evidence_quote="registered UDF VERSION shadowed by new builtin",
    )
    kb.run_dream_cycle([bc_only_self])

    # Excluded when authoring the exact same task_id
    _, hit_same_task = kb.retrieve_for_authoring(
        repo="pola-rs/polars", runner="cargo-nextest", task_id="polars-task-01", pr_number=9999
    )
    assert hit_same_task == []

    # Excluded when authoring the exact same PR number
    _, hit_same_pr = kb.retrieve_for_authoring(
        repo="pola-rs/polars", runner="cargo-nextest", task_id="polars-task-02", pr_number=4242
    )
    assert hit_same_pr == []

    # Excluded when cutoff_ts predates the badcase timestamp
    _, hit_before_cutoff = kb.retrieve_for_authoring(
        repo="pola-rs/polars",
        runner="cargo-nextest",
        task_id="polars-task-02",
        pr_number=9999,
        as_of_ts="2026-12-15T00:00:00Z",
    )
    assert hit_before_cutoff == []

    # Included for a different task & PR after the badcase timestamp
    _, hit_valid = kb.retrieve_for_authoring(
        repo="pola-rs/polars",
        runner="cargo-nextest",
        task_id="polars-task-02",
        pr_number=9999,
        as_of_ts="2026-12-25T00:00:00Z",
    )
    assert len(hit_valid) == 1
    assert hit_valid[0]["repo"] == "pola-rs/polars"


def test_dream_utility_decay_retires_stale_rules_and_temporal_normalization(tmp_path: Path) -> None:
    assert "(as of 2026-12-27)" in normalize_temporal_prose("Fixed yesterday in main", "2026-12-27")

    kb = AuthoringDreamKB(tmp_path / "kb")
    bc = AuthoringBadcase(
        badcase_id="bc-triton0001",
        anchor_id="repo-triton-gluon-layout-and-ast-compile",
        tier="repo",
        runner="pytest",
        repo="triton-lang/triton",
        path_prefixes=["python/triton/language"],
        mode="probe_type_a",
        source_kind="synthesize_maintainer",
        source_file="dummy.json",
        source_task_id="triton-01",
        source_pr="10",
        source_ts="2026-12-09",
        evidence_quote="BlockedLayout rejected by GluonSemantic.expand_dims",
    )
    kb.run_dream_cycle([bc])
    _, rules = kb.retrieve_for_authoring(repo="triton-lang/triton", task_id="triton-02", pr_number=11)
    assert len(rules) == 1
    rid = rules[0]["rule_id"]

    # 2 consecutive blind-skeptic false-defect rejections with 0 wins -> auto-marked `stale`
    kb.record_outcome([rid], verified=False, skeptic_rejected=True)
    out = kb.record_outcome([rid], verified=False, skeptic_rejected=True)
    assert rid in out["newly_stale"]

    _, after_stale = kb.retrieve_for_authoring(repo="triton-lang/triton", task_id="triton-02", pr_number=11)
    assert after_stale == []


def test_paired_and_split_authoring_ab_harness_and_cli(tmp_path: Path) -> None:
    rec_dir = _write_sample_receipts(tmp_path)
    kb_dir = tmp_path / "dream-kb"
    assert cli_main(["authoring-kb-dream", "--input", str(rec_dir), "--kb-dir", str(kb_dir)]) == 0

    # Create a candidate JSONL pool with 8 candidates across 2 repos
    cand_jsonl = tmp_path / "sqlglot_cands.jsonl"
    rows = [
        {"repo": "tobymao/sqlglot", "number": 8000 + i, "category": "A_merge" if i % 2 == 0 else "B_reject"}
        for i in range(8)
    ]
    cand_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    units = discover_candidates_for_ab(candidate_jsonls=[cand_jsonl], modes=("a_feature", "b_trap"))
    assert len(units) == 8

    # 1. Stratified split plan balances arms 4 vs 4
    split_plan = build_authoring_ab_plan(units, kb_dir=kb_dir, design="split", seed=7)
    assert split_plan["trial_counts_by_arm"] == {"control": 4, "treatment": 4}

    # 2. Paired plan runs both arms with checkpointing & blind skeptic audit metrics
    paired_plan = build_authoring_ab_plan(units, kb_dir=kb_dir, design="paired", seed=7)
    assert paired_plan["trial_counts_by_arm"] == {"control": 8, "treatment": 8}

    def fake_runner(
        unit: dict[str, object], arm: str, arm_kb: Path | None, _cutoff: str | None
    ) -> dict[str, object]:
        has_kb = arm == "treatment" and arm_kb is not None
        idx_num = int(str(unit["upstream_pr"])) - 8000
        # Simulate KB rescuing half of failures on first pass with lower token & verify cost
        verified = True if has_kb and idx_num < 6 else (idx_num < 2)
        first_pass = verified and has_kb
        return {
            "verified": verified,
            "escalated": not first_pass,
            "authoring_kb": {"enabled": has_kb, "rule_ids": []},
            "metrics": {
                "total_attempts": 1 if first_pass else 3,
                "first_pass_verified": first_pass,
                "total_tokens": 4200 if first_pass else 11500,
                "verify_elapsed_sec": 12.5 if first_pass else 38.0,
            },
        }

    skeptic = [
        {"unit_id": units[0]["unit_id"], "arm": "control", "false_defect": True},
        {"unit_id": units[0]["unit_id"], "arm": "treatment", "false_defect": False},
    ]
    ab_out = tmp_path / "ab-run"
    rep = run_authoring_ab_trials(
        paired_plan, out_dir=ab_out, runner_fn=fake_runner, skeptic_verdicts=skeptic
    )
    assert rep["control"]["effective_yield_count"] == 2
    assert rep["treatment"]["effective_yield_count"] == 6
    assert rep["comparison"]["effective_yield_delta_pp"] == 50.0
    assert rep["comparison"]["rescued_fail_to_pass"] == 4
    assert rep["comparison"]["regressed_pass_to_fail"] == 0
    assert rep["comparison"]["tokens_per_qualified_delta_pct"] < 0
    assert rep["control"]["blind_false_defect_rate"] == 100.0
    assert rep["treatment"]["blind_false_defect_rate"] == 0.0
    assert (ab_out / "ab_report.md").is_file()

    # Also test CLI plan-only mode
    cli_ab_dir = tmp_path / "cli-ab"
    rc = cli_main(
        [
            "authoring-ab",
            "--kb-dir",
            str(kb_dir),
            "--design",
            "paired",
            "--candidates-jsonl",
            str(cand_jsonl),
            "--plan-only",
            "--out-dir",
            str(cli_ab_dir),
        ]
    )
    assert rc == 0
    assert (cli_ab_dir / "ab_plan.json").is_file()


def test_repo_archetype_submodule_routing_and_mode_scoping(tmp_path: Path) -> None:
    # 1. 3-Archetype classification across all 7 repos
    assert infer_archetype("tobymao/sqlglot") == "pure_compiler_sql"
    assert infer_archetype("duckdb/duckdb") == "pure_compiler_sql"
    assert infer_archetype("pola-rs/polars") == "pure_compiler_sql"
    assert infer_archetype("astral-sh/ruff") == "pure_compiler_sql"
    assert infer_archetype("sgl-project/sglang") == "stateful_runtime"
    assert infer_archetype("marimo-team/marimo") == "stateful_runtime"
    assert infer_archetype("triton-lang/triton") == "gpu_mlir_compiler"

    # 2. Submodule path routing within each repo
    assert (
        resolve_repo_anchor("pola-rs/polars", ["crates/polars-plan/src/plans/conversion/dsl_to_ir.rs"])
        == "repo-polars-plan-and-stream"
    )
    assert (
        resolve_repo_anchor("pola-rs/polars", ["crates/polars-sql/src/context.rs"])
        == "repo-polars-udf-precedence-and-crate-exports"
    )
    assert (
        resolve_repo_anchor("duckdb/duckdb", ["extension/parquet/column_reader.cpp"])
        == "repo-duckdb-execution-and-parquet"
    )
    assert (
        resolve_repo_anchor("duckdb/duckdb", ["src/optimizer/join_filter_pushdown_optimizer.cpp"])
        == "repo-duckdb-binder-and-sqllogictest"
    )
    assert (
        resolve_repo_anchor("astral-sh/ruff", ["crates/ruff_linter/src/rules/pyupgrade/mod.rs"])
        == "repo-ruff-linter-and-diagnostic"
    )
    assert (
        resolve_repo_anchor("astral-sh/ruff", ["crates/ty_python_semantic/src/types/relation.rs"])
        == "repo-ruff-ty-mdtest-harness"
    )
    assert (
        resolve_repo_anchor("marimo-team/marimo", ["marimo/_ast/pytest.py"])
        == "repo-marimo-ast-and-reactive-dag"
    )
    assert (
        resolve_repo_anchor("triton-lang/triton", ["python/triton/runtime/jit.py"])
        == "repo-triton-runtime-jit-and-autotune"
    )

    # 3. `internal-whitebox-coupling` must NOT apply to `a_feature` (marimo negative-transfer fix)
    assert "a_feature" not in AUTHORING_ANCHORS["internal-whitebox-coupling"].modes
    assert "b_trap" in AUTHORING_ANCHORS["internal-whitebox-coupling"].modes

    # 4. Every AnchorSpec passes Gate-3 hygiene across all layered text fields
    for aid, spec in AUTHORING_ANCHORS.items():
        blob = "\n".join([spec.title, spec.trigger, spec.directive, spec.summary_l0, spec.detail_l1])
        assert check_pitfall_hygiene(blob) == [], f"Hygiene violation in {aid}"


def test_progressive_l0_l1_l2_disclosure_and_related_pr_guard(tmp_path: Path) -> None:
    kb = AuthoringDreamKB(tmp_path / "kb")
    badcases = [
        AuthoringBadcase(
            badcase_id="bc-pol-sql-1",
            anchor_id="repo-polars-udf-precedence-and-crate-exports",
            tier="repo",
            runner="cargo-nextest",
            repo="pola-rs/polars",
            path_prefixes=["crates/polars-sql"],
            mode="b_trap",
            source_kind="followup_chain_miner",
            source_file="chains_report.json",
            source_task_id="polars-chain-31457-31460",
            source_pr="31457",
            source_ts="2026-12-10T00:00:00Z",
            evidence_quote="fix: Resolve SQL DISTINCT ON keys like ORDER BY items",
            extra={"related_prs": ["31457", "31460"]},
        ),
        AuthoringBadcase(
            badcase_id="bc-pol-plan-1",
            anchor_id="repo-polars-plan-and-stream",
            tier="repo",
            runner="cargo-nextest",
            repo="pola-rs/polars",
            path_prefixes=["crates/polars-plan"],
            mode="b_trap",
            source_kind="followup_chain_miner",
            source_file="chains_report.json",
            source_task_id="polars-chain-30914-31340",
            source_pr="30914",
            source_ts="2026-12-10T00:00:00Z",
            evidence_quote="fix: Return a scalar from gather with a scalar index",
            extra={"related_prs": ["30914", "31340"]},
        ),
        AuthoringBadcase(
            badcase_id="bc-nextest-1",
            anchor_id="cargo-nextest-private-crate-or-mdtest-parse",
            tier="runner",
            runner="cargo-nextest",
            repo="pola-rs/polars",
            path_prefixes=[],
            mode="b_trap",
            source_kind="synthesize_maintainer",
            source_file="probe.json",
            source_task_id="polars-probe-1",
            source_pr="30001",
            source_ts="2026-12-09T00:00:00Z",
            evidence_quote="error[E0603]: module is private",
        ),
        AuthoringBadcase(
            badcase_id="bc-pre-1",
            anchor_id="pre-existing-behavior-attribution",
            tier="global",
            runner="*",
            repo="pola-rs/polars",
            path_prefixes=[],
            mode="b_trap",
            source_kind="synthesize_maintainer",
            source_file="probe.json",
            source_task_id="polars-probe-2",
            source_pr="30002",
            source_ts="2026-12-09T00:00:00Z",
            evidence_quote="pre_existing_not_regression on base branch",
        ),
    ]
    kb.run_dream_cycle(badcases)

    # Leakage guard also blocks PR-2 (`31460`) via `related_prs`!
    _, blocked_pr2 = kb.retrieve_for_authoring(
        repo="pola-rs/polars",
        runner="cargo-nextest",
        mode="b_trap",
        task_id="polars-eval-new",
        pr_number=31460,
        paths=["crates/polars-sql/src/context.rs"],
    )
    assert all(r["anchor_id"] != "repo-polars-udf-precedence-and-crate-exports" for r in blocked_pr2)

    # Create L0 -> L1 -> L2 session for a brand-new Polars planner PR (`crates/polars-plan/...`)
    sess = kb.create_progressive_session(
        repo="pola-rs/polars",
        runner="cargo-nextest",
        mode="b_trap",
        task_id="polars-eval-99999",
        pr_number=99999,
        paths=["crates/polars-plan/src/plans/aexpr/mod.rs"],
        query_text="scalar function arguments in planner",
    )
    l0 = sess.render_l0_guidance()
    assert len(l0) <= 1400
    assert "Archetype [Compiler / SQL Kernel]" in l0
    assert "Polars Plan/Stream" in l0
    assert "On-Demand Playbook Index" in l0
    assert len(sess.l0_core_ids) == 2
    assert len(sess.l0_catalog_ids) >= 2

    # L1a: Explicit `read_kb` expands the runner playbook
    runner_cid = next(
        rid for rid, r in sess.by_id.items() if r["anchor_id"] == "cargo-nextest-private-crate-or-mdtest-parse"
    )
    expanded = sess.expand_card_l1(runner_cid)
    assert "KB Playbook" in expanded
    assert "E0603" in expanded
    assert runner_cid in sess.l1_expanded_ids

    # L1b: Path-triggered auto-disclosure when writer reads `crates/polars-sql/src/context.rs`
    auto_sql = sess.auto_disclose_for_paths_l1(["crates/polars-sql/src/context.rs"])
    assert "Auto-Disclosed Submodule Playbook" in auto_sql
    assert "Polars Core/SQL" in auto_sql
    # Calling a second time on the same submodule does not duplicate disclosure
    assert sess.auto_disclose_for_paths_l1(["crates/polars-sql/src/macros.rs"]) == ""

    # L2: Error-triggered recovery playbook on Rust compile error (`E0432` / `invalid_poc`)
    l2_compile = sess.render_l2_error_guidance(
        verdict={"status": "invalid_poc", "stderr_tail": "error[E0432]: unresolved import `polars_plan::private`"}
    )
    assert "L2 Error-Targeted Recovery Playbook" in l2_compile
    assert runner_cid in sess.l2_error_ids
    assert "pub(crate)" in l2_compile

    # L2: Error-triggered recovery playbook on `pre_existing_not_regression`
    l2_pre = sess.render_l2_error_guidance(
        verdict={"status": "pre_existing_not_regression", "main_failed": ["test_trap_pr_01"]}
    )
    assert "Exclude pre-existing main failures" in l2_pre


def test_synthesize_maintainer_multi_json_l1_l2_and_b_trap_early_abstain(tmp_path: Path) -> None:
    import sys as _sys
    import tarfile as _tarfile

    import pytest

    synth_dir = (
        Path(__file__).resolve().parents[2]
        / "coding-agent-eval-lab"
        / "datasets"
        / "live-pr-maintainer"
    )
    if not (synth_dir / "synthesize_maintainer.py").is_file():
        pytest.skip("sibling live-pr-maintainer workspace not present")
    if str(synth_dir) not in _sys.path:
        _sys.path.insert(0, str(synth_dir))
    import synthesize_maintainer as sm  # type: ignore

    # Build a small KB
    kb_dir = tmp_path / "kb"
    rec_dir = _write_sample_receipts(tmp_path)
    mined = mine_authoring_badcases([rec_dir])
    AuthoringDreamKB(kb_dir).run_dream_cycle(mined["badcases"])

    # Build a minimal task_dir with `base.tar.gz` containing two sqlglot files
    task_dir = tmp_path / "task"
    (task_dir / "prs").mkdir(parents=True)
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "task_id": "sqlglot-progressive-test-01",
                "repo": "tobymao/sqlglot",
                "runner": "pytest",
                "prs": [
                    {
                        "id": "pr-01",
                        "upstream_pr": 99901,
                        "title": "fix(optimizer): simplify cast",
                        "source_paths": ["sqlglot/optimizer/simplify.py"],
                        "test_paths": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (task_dir / "prs" / "pr-01.patch").write_text(
        "diff --git a/sqlglot/optimizer/simplify.py b/sqlglot/optimizer/simplify.py\n"
        "--- a/sqlglot/optimizer/simplify.py\n+++ b/sqlglot/optimizer/simplify.py\n"
        "@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n",
        encoding="utf-8",
    )
    (task_dir / "prs" / "pr-01.md").write_text("Simplify cast handling.\n", encoding="utf-8")

    src_root = tmp_path / "base_src"
    (src_root / "sqlglot" / "optimizer").mkdir(parents=True)
    (src_root / "sqlglot" / "generators").mkdir(parents=True)
    (src_root / "sqlglot" / "optimizer" / "simplify.py").write_text("def simplify(node):\n    return node\n", encoding="utf-8")
    (src_root / "sqlglot" / "generators" / "postgres.py").write_text("def generate_pg(node):\n    return str(node)\n", encoding="utf-8")
    with _tarfile.open(task_dir / "base.tar.gz", "w:gz") as tf:
        tf.add(src_root / "sqlglot" / "optimizer" / "simplify.py", arcname="sqlglot/optimizer/simplify.py")
        tf.add(src_root / "sqlglot" / "generators" / "postgres.py", arcname="sqlglot/generators/postgres.py")

    # Case A: `b_trap` early-abstain on attempt 1 (`no_regression_found=True`) -> stops after 1 attempt!
    abstain_calls: list[str] = []

    def abstain_llm(prompt: str, *, model: str) -> str:
        abstain_calls.append(prompt)
        return json.dumps(
            {
                "hypothesis": "Style-only change with no public regression.",
                "test_filename": "",
                "test_code": "",
                "no_regression_found": True,
            }
        )

    res_abstain = sm.synthesize_pr_with_llm(
        task_dir,
        "pr-01",
        mode="b_trap",
        sol_attempts=2,
        authoring_kb=kb_dir,
        llm_caller=abstain_llm,
        verifier=lambda *_a: {"status": "clean_no_regression"},
    )
    assert res_abstain["status"] == "candidate_dropped_non_blocking"
    assert len(res_abstain["attempts"]) == 1
    assert len(abstain_calls) == 1
    assert "Progressive Dream KB" in abstain_calls[0]

    # Case B: Multi-JSON lookup in `_investigate` + L1 `read_kb` + L2 error recovery on attempt 2!
    seen_prompts: list[str] = []
    turn_counter = {"n": 0}

    def progressive_llm(prompt: str, *, model: str) -> str:
        seen_prompts.append(prompt)
        turn_counter["n"] += 1
        n = turn_counter["n"]
        if n == 1:
            # Emit TWO consecutive JSON lookup objects in a single turn (previously crashed `json.loads`!)
            m = next(
                line.split("`")[1]
                for line in prompt.splitlines()
                if line.strip().startswith("- `akb-")
            )
            return (
                json.dumps({"action": "search", "query": "generate_pg", "path": "sqlglot"})
                + "\n"
                + json.dumps({"action": "read_kb", "card_id": m})
            )
        if n == 2:
            return json.dumps({"action": "read", "path": "sqlglot/generators/postgres.py", "line": 1})
        if n == 3:
            # Attempt 1 draft -> will fail verifier with ImportError (`invalid_poc`)
            return json.dumps(
                {
                    "hypothesis": "First try",
                    "test_filename": "test_trap_pr_01.py",
                    "test_code": "import tests_nonexistent_helper\ndef test_trap_pr_01(): assert False\n",
                    "no_regression_found": False,
                }
            )
        # Attempt 2 -> receives L2 Error-Targeted Recovery Playbook!
        return json.dumps(
            {
                "hypothesis": "Fixed standalone pytest imports",
                "test_filename": "test_trap_pr_01.py",
                "test_code": "def test_trap_pr_01():\n    assert 1 == 2\n",
                "no_regression_found": False,
            }
        )

    verify_calls = {"v": 0}

    def fake_verifier(_td: Path, _pid: str, _code: str) -> dict[str, object]:
        verify_calls["v"] += 1
        if verify_calls["v"] == 1:
            return {
                "status": "invalid_poc",
                "stderr_tail": "ModuleNotFoundError: No module named 'tests_nonexistent_helper'",
                "main_passed": [],
                "main_failed": [],
                "pr_passed": [],
                "pr_failed": [],
            }
        return {
            "status": "tainted_type_a",
            "tainted": True,
            "main_passed": ["test_trap_pr_01"],
            "main_failed": [],
            "pr_passed": [],
            "pr_failed": ["test_trap_pr_01"],
        }

    res_prog = sm.synthesize_pr_with_llm(
        task_dir,
        "pr-01",
        mode="b_trap",
        sol_attempts=2,
        authoring_kb=kb_dir,
        llm_caller=progressive_llm,
        verifier=fake_verifier,
    )
    assert res_prog["verified"] is True
    assert len(res_prog["attempts"]) == 2
    assert res_prog["authoring_kb"]["disclosure_mode"] == "progressive_l0_l1_l2"
    assert len(res_prog["authoring_kb"]["l1_expanded_ids"]) >= 1
    assert len(res_prog["authoring_kb"]["l2_error_ids"]) >= 1
    # Prompt on turn 2 contained both the `search` result AND the `read_kb` playbook expansion!
    assert "KB Playbook" in seen_prompts[1]
    assert "generate_pg" in seen_prompts[1]
    # Prompt on attempt 2 (turn 4) switched to L2 Error-Targeted Recovery Playbook!
    assert "L2 Error-Targeted Recovery Playbook" in seen_prompts[3]


def test_emergent_anchor_consolidation_l0_l1_sync_and_targeted_blame(tmp_path: Path) -> None:
    kb = AuthoringDreamKB(tmp_path / "kb")

    # 1. Single emergent badcase outside fixed `AUTHORING_ANCHORS` stages as `candidate`, not `active`
    em1 = {
        "badcase_id": "bc-em-1",
        "anchor_id": "emergent-async-generator-cleanup",
        "tier": "runner",
        "runner": "pytest",
        "repo": "marimo-team/marimo",
        "mode": "b_trap",
        "source_task_id": "marimo-t1",
        "source_pr": "501",
        "source_ts": "2026-12-10T00:00:00Z",
        "evidence_quote": "RuntimeWarning: asynchronous generator was never awaited on teardown",
        "extra": {
            "emergent_spec": {
                "tier": "runner",
                "runner": "pytest",
                "title": "Close async generators explicitly in standalone pytest loops",
                "trigger": "When testing async stream generators under pytest",
                "directive": "Always await `agen.aclose()` inside a `finally` block so event-loop teardown stays deterministic.",
            }
        },
    }
    s1 = kb.run_dream_cycle([em1])
    assert s1["active_rules_total"] == 0
    snap1 = kb.load_active_snapshot()
    em_rule_1 = next(iter(snap1["rules"].values()))
    assert em_rule_1["status"] == "candidate" and em_rule_1["emergent"] is True

    # 2. Second independent occurrence promotes emergent rule to `active`, and `organizer_fn` syncs L0 & L1!
    em2 = {
        **em1,
        "badcase_id": "bc-em-2",
        "source_task_id": "marimo-t2",
        "source_pr": "502",
    }
    std_bc = AuthoringBadcase(
        badcase_id="bc-wb-1",
        anchor_id="internal-whitebox-coupling",
        tier="global",
        runner="*",
        repo="marimo-team/marimo",
        path_prefixes=[],
        mode="b_trap",
        source_kind="review_supervise",
        source_file="sup.json",
        source_task_id="marimo-t3",
        source_pr="503",
        source_ts="2026-12-10T00:00:00Z",
        evidence_quote="Test bypasses public entrypoint via bare private helper call",
    )

    def custom_organizer(rule_seed: dict[str, str], _quotes: list[str]) -> dict[str, str] | None:
        if rule_seed["anchor_id"] == "emergent-async-generator-cleanup":
            return {
                "title": rule_seed["title"],
                "trigger": rule_seed["trigger"],
                "directive": "Consolidated directive: wrap async streams in `try ... finally: await gen.aclose()`.",
            }
        return None

    s2 = kb.run_dream_cycle([em1, em2, std_bc], organizer_fn=custom_organizer)
    assert s2["active_rules_total"] == 2

    sess = kb.create_progressive_session(
        repo="marimo-team/marimo",
        runner="pytest",
        mode="b_trap",
        task_id="marimo-t99",
        pr_number=999,
    )
    l0_text = sess.render_l0_guidance()
    em_rid = next(rid for rid, r in sess.by_id.items() if r["anchor_id"] == "emergent-async-generator-cleanup")
    wb_rid = next(rid for rid, r in sess.by_id.items() if r["anchor_id"] == "internal-whitebox-coupling")
    assert "Consolidated directive: wrap async streams" in l0_text
    assert "Consolidated directive: wrap async streams" in sess.expand_card_l1(em_rid)

    # 3. Targeted blame (`violated_rule_ids=[wb_rid]`) retires `wb_rid` after 2 white-box rejections
    #    WITHOUT penalizing or retiring innocent bystander `em_rid`!
    kb.record_outcome([em_rid, wb_rid], verified=False, skeptic_rejected=True, violated_rule_ids=[wb_rid])
    fb2 = kb.record_outcome([em_rid, wb_rid], verified=False, skeptic_rejected=True, violated_rule_ids=[wb_rid])
    assert wb_rid in fb2["newly_stale"]
    assert em_rid not in fb2["newly_stale"]
    snap_after = kb.load_active_snapshot()
    assert snap_after["rules"][wb_rid]["status"] == "stale"
    assert snap_after["rules"][em_rid]["status"] == "active"
    assert snap_after["rules"][em_rid]["utility"]["skeptic_rejections"] == 0
