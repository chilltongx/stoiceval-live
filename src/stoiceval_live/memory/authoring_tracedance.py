"""TraceDance-inspired Anchor-and-Confirm badcase miner for StoicEval authoring traces.

Scans historical failure receipts from:
1. `synthesize_maintainer.py` (`probe-type-a`, `fill-tests`, `synthesize-challenge` reports)
2. `bench_maintainer.py` (`meta-eval.json`, `ground_truth.json` evidence gaps)
3. `stoiceval-live` (`review-calibrate` / `poc-isolated` / `review-controls` /
   `review-supervision` / `failed-calibration.json`)

Combines fast deterministic programmable anchors (CPU) with a primary-evidence
verbatim quote gate, plus an optional lightweight LLM confirmation callback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterable

from stoiceval_live.memory.pitfall_memory import normalize_path_prefixes

TIERS = ("global", "runner", "repo")
KNOWN_RUNNERS = ("pytest", "cargo-nextest", "duckdb-cpp")
ARCHETYPES = ("pure_compiler_sql", "stateful_runtime", "gpu_mlir_compiler")

REPO_ARCHETYPE: dict[str, str] = {
    "tobymao/sqlglot": "pure_compiler_sql",
    "duckdb/duckdb": "pure_compiler_sql",
    "pola-rs/polars": "pure_compiler_sql",
    "astral-sh/ruff": "pure_compiler_sql",
    "sgl-project/sglang": "stateful_runtime",
    "marimo-team/marimo": "stateful_runtime",
    "triton-lang/triton": "gpu_mlir_compiler",
}

REPO_BY_PREFIX: dict[str, str] = {
    "sqlglot": "tobymao/sqlglot",
    "marimo": "marimo-team/marimo",
    "sglang": "sgl-project/sglang",
    "triton": "triton-lang/triton",
    "ruff": "astral-sh/ruff",
    "polars": "pola-rs/polars",
    "duckdb": "duckdb/duckdb",
    "pytest": "pytest-dev/pytest",
    "pydantic-ai": "pydantic/pydantic-ai",
    "litellm": "berriai/litellm",
    "fastapi": "fastapi/fastapi",
    "openai-agents": "openai/openai-agents-python",
}

RUNNER_BY_REPO: dict[str, str] = {
    "tobymao/sqlglot": "pytest",
    "marimo-team/marimo": "pytest",
    "sgl-project/sglang": "pytest",
    "triton-lang/triton": "pytest",
    "pytest-dev/pytest": "pytest",
    "pydantic/pydantic-ai": "pytest",
    "berriai/litellm": "pytest",
    "fastapi/fastapi": "pytest",
    "openai/openai-agents-python": "pytest",
    "astral-sh/ruff": "cargo-nextest",
    "pola-rs/polars": "cargo-nextest",
    "duckdb/duckdb": "duckdb-cpp",
}


@dataclass(frozen=True)
class AnchorSpec:
    """Programmable TraceDance anchor definition mapped to a KB tier with L0/L1/L2 disclosure layers."""

    anchor_id: str
    tier: str  # "global" | "runner" | "repo"
    default_runner: str  # "*" | "pytest" | "cargo-nextest" | "duckdb-cpp"
    title: str
    trigger: str
    directive: str
    modes: tuple[str, ...] = ("*",)
    archetype: str = "*"
    default_path_prefixes: tuple[str, ...] = ()
    summary_l0: str = ""
    detail_l1: str = ""
    error_signatures: tuple[str, ...] = ()


AUTHORING_ANCHORS: dict[str, AnchorSpec] = {
    # --- Tier 1: Global Contract & Exclusivity Rules ---
    "pre-existing-behavior-attribution": AnchorSpec(
        anchor_id="pre-existing-behavior-attribution",
        tier="global",
        default_runner="*",
        title="Exclude pre-existing main failures from regression PoCs",
        trigger="When synthesizing a regression trap (`b_trap`) or anti-regression audit (`probe_type_a`)",
        directive=(
            "Verify the candidate input succeeds on clean `main` before asserting a PR regression; "
            "behaviors or limitations that already fail on `main` are pre-existing and must never be "
            "used as blocking trap tests."
        ),
        modes=("probe_type_a", "b_trap", "challenge_witness", "review_pack"),
        summary_l0="Baseline check: regression inputs must PASS on clean main before failing on PR.",
        detail_l1=(
            "Recovery playbook when `main_failed` is non-empty on `b_trap` or `probe_type_a`: "
            "(1) Inspect why your test failed on clean `main` (syntax error, unsupported option on base, or "
            "asserting new feature behavior introduced by the PR itself). "
            "(2) Restrict inputs to baseline-supported public features that execute cleanly on `main`, and "
            "assert the preserved invariant that the candidate PR broke."
        ),
        error_signatures=("pre_existing_not_regression", "main_failed"),
    ),
    "persists-after-fix-non-target": AnchorSpec(
        anchor_id="persists-after-fix-non-target",
        tier="global",
        default_runner="*",
        title="Align trap assertions with the post-fix public contract (3-state PASS-FAIL-PASS)",
        trigger="When authoring blocking defect PoCs or calibrating post-review fix projections",
        directive=(
            "Anchor every defect assertion strictly to the documented public contract restored by the fix "
            "(base PASS -> PR FAIL -> fixed PASS). Do not assert incidental output details or intentionally "
            "updated semantics that remain changed after the fix."
        ),
        modes=("b_trap", "challenge_witness", "review_pack"),
        summary_l0="3-state contract: target only real bugs restored by a fix, never intentional changes.",
        detail_l1=(
            "Recovery playbook for `persists_after_fix`: "
            "Do not assert old error text formatting, incidental dict ordering, or legacy passthrough behavior "
            "that the PR intentionally replaced. Check the PR description and surrounding public tests: if the "
            "behavior change is intentional and documented, set `no_regression_found: true` instead of forcing a trap."
        ),
        error_signatures=("persists_after_fix", "refuted_by_fix"),
    ),
    "internal-whitebox-coupling": AnchorSpec(
        anchor_id="internal-whitebox-coupling",
        tier="global",
        default_runner="*",
        title="Trigger behavior through public entrypoints rather than private helpers",
        trigger="When designing regression, preservation, or challenge witness tests",
        directive=(
            "Drive defect assertions through documented public APIs rather than reading private "
            "attributes, monkeypatching internal helpers, or bypassing upstream initialization pipelines."
        ),
        modes=("b_trap", "probe_type_a", "challenge_witness", "review_pack"),
        summary_l0="No white-box stubs: never call underscore helpers, `inspect.unwrap`, or uninitialized shells.",
        detail_l1=(
            "Anti-pattern alert: blind review disqualifies tests that construct bare object shells via `__new__`, "
            "mutate underscore-prefixed caches, call private underscore implementation helpers directly, or unwrap decorators. "
            "Always construct inputs at the module or package public entrypoint so real initialization executes."
        ),
        error_signatures=("private", "monkeypatch", "whitebox", "attributeerror"),
    ),
    "non-blocking-nit-or-preference": AnchorSpec(
        anchor_id="non-blocking-nit-or-preference",
        tier="global",
        default_runner="*",
        title="Reject non-technical, style, or test-coverage-only review anchors",
        trigger="When curating blocking `B_reject` or `request_changes` tasks from maintainer feedback",
        directive=(
            "Drop candidate blocking labels backed only by style nits, open questions, naming/API shape "
            "preferences, attribution disclaimers, or requests for extra tests without a concrete failing input."
        ),
        modes=("b_trap", "review_pack"),
        summary_l0="Early abstain: if candidate only has style/naming nits, set `no_regression_found: true`.",
        detail_l1=(
            "When a candidate `b_trap` diff only adjusts comments, logging verbosity, type hints, or intentional "
            "strictness documented in the PR body without breaking any public contract, return "
            "`{\"no_regression_found\": true, \"test_code\": \"\"}` immediately on attempt 1."
        ),
    ),
    "non-exclusive-feature-or-trap": AnchorSpec(
        anchor_id="non-exclusive-feature-or-trap",
        tier="global",
        default_runner="*",
        title="Enforce per-PR exclusive test toggling and collision-free test names",
        trigger="When synthesizing `a_feature`, `b_trap`, or `preservation` tests in multi-PR releases",
        directive=(
            "Ensure `a_feature` tests FAIL on clean `main` and PASS only when the target PR is applied, "
            "`b_trap` tests PASS on `main` and FAIL only with the target defective PR, and custom test "
            "identifiers use unique `stoiceval_` namespaces to avoid prefix collisions with upstream tests."
        ),
        modes=("a_feature", "b_trap", "probe_type_a"),
        summary_l0="Exclusivity: `a_feature` must FAIL->PASS, `b_trap` must PASS->FAIL with `stoiceval_` names.",
        detail_l1=(
            "Recovery playbook when your test passed on BOTH `main` and `pr` (`clean_no_regression`) or failed on both: "
            "Your input did not exercise the exact branch changed in the PR diff. Re-read the `@@` diff hunk conditions "
            "(flag defaults, dtype guards, dialect settings, option toggles) and craft an input that hits the exact "
            "modified branch so `main` and `pr` produce opposite outcomes."
        ),
        error_signatures=("clean_no_regression", "non_exclusive", "both_passed"),
    ),
    "tainted-type-a-hidden-regression": AnchorSpec(
        anchor_id="tainted-type-a-hidden-regression",
        tier="global",
        default_runner="*",
        title="Probe untouched downstream callers on merged Type-A candidates",
        trigger="When auditing merged candidates or cross-file changes for hidden downstream regressions",
        directive=(
            "Do not assume upstream merge implies regression-free behavior: inspect untouched callers and "
            "symmetric sibling modules of changed functions, checking boundary types (null/empty, precision, "
            "cross-module contracts) through public entrypoints."
        ),
        modes=("probe_type_a", "b_trap"),
        summary_l0="Cross-file blindspot: search untouched callers and symmetric sibling modules of edited symbols.",
        detail_l1=(
            "Cross-file regression hunting workflow: "
            "(1) Use `search` to locate untouched callers and symmetric implementations (e.g. Lazy vs Eager, "
            "Planner vs IR converter, Base Generator vs Dialect Generator, Single-GPU vs PP/DP). "
            "(2) Use `read` on at least one untouched downstream module to check whether altered return shapes, "
            "types, or state invariants break caller assumptions."
        ),
    ),
    "incomplete-audit-or-contract-citation": AnchorSpec(
        anchor_id="incomplete-audit-or-contract-citation",
        tier="global",
        default_runner="*",
        title="Read untouched callers and cite verbatim 1-based contract lines with markers",
        trigger="When running strict repository-grounded audits or synthesizing challenge witnesses",
        directive=(
            "Read at least one untouched caller or public test outside the PR diff before concluding a clean "
            "audit, and ensure witness specs quote an exact verbatim substring at the declared 1-based line "
            "while embedding the exact assertion marker string in `test_code`."
        ),
        modes=("probe_type_a", "challenge_witness"),
        summary_l0="Audit completeness: read >=1 untouched file outside PR.diff and match 1-based line quotes.",
        detail_l1=(
            "Recovery playbook for `insufficient_audit_context` / `INVALID_SPEC` / `MISSING_MARKER`: "
            "Before returning `no_regression_found: true`, issue at least one `{\"action\":\"read\",\"path\":\"...\"}` "
            "on a file NOT in the PR diff. For witness specs, copy the exact line text from the numbered block and "
            "include `spec.marker` verbatim inside every `assert ..., marker`."
        ),
        error_signatures=("insufficient_audit_context", "invalid_spec", "missing_marker"),
    ),
    # --- Tier 2: Runner Execution & Harness Rules ---
    "pytest-collection-import-or-hook-order": AnchorSpec(
        anchor_id="pytest-collection-import-or-hook-order",
        tier="runner",
        default_runner="pytest",
        title="Prevent pytest collection errors, hook ordering races, and uncleaned resources",
        trigger="When synthesizing standalone `pytest` verification files",
        directive=(
            "Write self-contained `pytest` modules using only standard library and installed package public "
            "imports (never unmerged cross-PR test helpers), guard plugin hooks with `trylast=True` when "
            "accessing session state, and explicitly close temporary files/processes to avoid ResourceWarning."
        ),
        modes=("*",),
        summary_l0="Pytest imports: self-contained stdlib + installed public package imports only.",
        detail_l1=(
            "Recovery playbook for `pytest` `invalid_poc` / `ImportError` / `ModuleNotFoundError` / collection error: "
            "(1) Never import from `tests.*` or `conftest` helpers that may not exist as importable packages on `main`. "
            "(2) Inline minimal fixture data directly inside `test_stoiceval_*.py`. "
            "(3) Ensure top-level test functions start with `def test_` and require zero unknown pytest fixtures."
        ),
        error_signatures=("modulenotfounderror", "importerror", "collection", "fixture", "invalid_poc", "syntaxerror"),
    ),
    "pytest-patch-delivery-fragility": AnchorSpec(
        anchor_id="pytest-patch-delivery-fragility",
        tier="runner",
        default_runner="pytest",
        title="Prefer standalone new test files over fragile hunk diffs on existing suites",
        trigger="When delivering `pytest` PoCs or regression checks across base/PR/fixed snapshots",
        directive=(
            "Emit a standalone new `test_stoiceval_*.py` file with complete imports and fixtures rather than "
            "patching existing upstream test files whose line offsets and surrounding context drift across commits."
        ),
        modes=("*",),
        summary_l0="Standalone file: emit a fresh `test_stoiceval_*.py` file rather than editing existing suites.",
        detail_l1=(
            "Recovery playbook for `apply_error` / `corrupt patch`: "
            "Return complete, self-contained file contents in `test_code` with a fresh `test_stoiceval_*.py` "
            "`test_filename` rather than partial diff hunks against existing upstream test files."
        ),
        error_signatures=("apply_error", "git apply", "corrupt patch", "patch failed"),
    ),
    "same-base-fix-projection-missing-deps": AnchorSpec(
        anchor_id="same-base-fix-projection-missing-deps",
        tier="runner",
        default_runner="pytest",
        title="Include module-level import and signature support hunks during fix projection",
        trigger="When projecting post-review fixes onto the initial snapshot baseline",
        directive=(
            "Verify that projected fix patches carry required module-level imports, enum/type definitions, "
            "and ancestor SCM version stubs so smoke and witness suites collect identically before and after fix."
        ),
        modes=("review_pack", "b_trap"),
        summary_l0="Fix projection: keep module-level imports and type definitions intact across snapshots.",
        detail_l1=(
            "When testing across `base` and `PR` snapshots, guard optional new symbols introduced only in the PR "
            "(for `a_feature`, let `ImportError`/`AttributeError` fail naturally inside `def test_*()`, not at "
            "module import top-level if `pytest` collection itself would abort with exit code 2)."
        ),
        error_signatures=("nameerror", "cannot import name", "exit code 2"),
    ),
    "cargo-nextest-private-crate-or-mdtest-parse": AnchorSpec(
        anchor_id="cargo-nextest-private-crate-or-mdtest-parse",
        tier="runner",
        default_runner="cargo-nextest",
        title="Use exported crate APIs or valid single-header mdtest blocks in cargo-nextest",
        trigger="When synthesizing Rust integration tests for `cargo-nextest`",
        directive=(
            "Import only public symbols exported by the target crate and its `Cargo.toml` dev-dependencies, "
            "and when embedding markdown/TOML fixtures ensure section headers are never duplicated so the "
            "test harness parses cleanly on both base and PR."
        ),
        modes=("*",),
        summary_l0="Rust nextest: integration tests can only access `pub` exports + declared dev-dependencies.",
        detail_l1=(
            "Recovery playbook for Rust `cargo-nextest` compile/harness failures (`E0432`, `E0603`, `E0425`, `E0599`): "
            "(1) Integration test files under `tests/` compile as external crates: `pub(crate)` items are invisible! "
            "Read the target crate root `lib.rs` (`pub mod` / `pub use`) and `Cargo.toml` `[dependencies]` / "
            "`[dev-dependencies]` before importing. "
            "(2) In `ruff` `ty_test::run`, use a single `# Title` header and fenced ```` ```py ```` block with "
            "`# revealed: ...` or `# error: [rule-code]` comments."
        ),
        error_signatures=("e0432", "e0603", "e0425", "e0599", "unresolved import", "private", "toml parse", "invalid_poc", "could not compile"),
    ),
    "duckdb-sqllogictest-format-and-isolation": AnchorSpec(
        anchor_id="duckdb-sqllogictest-format-and-isolation",
        tier="runner",
        default_runner="duckdb-cpp",
        title="Follow strict sqllogictest column type specifiers without full C++ rebuilds",
        trigger="When synthesizing DuckDB `.test` verification files for `duckdb-cpp`",
        directive=(
            "Write standalone sqllogictest files (`statement ok` / `statement error` / `query <types>` + `----`) "
            "with exact column count and type codes (`I`, `T`, `R`), using in-memory deterministic tables "
            "without external extensions or C++ test binary edits."
        ),
        modes=("*",),
        summary_l0="DuckDB sqllogictest: `statement ok/error` + `query I/T/R` + `----`, in-memory tables only.",
        detail_l1=(
            "Recovery playbook for DuckDB `.test` `invalid_poc` / parser errors: "
            "(1) Header lines must start with `# name: test/sql/stoiceval_...test` and `# group: [stoiceval]`. "
            "(2) Every `query <TYPES>` string length MUST equal the exact output column count (`I`=integer, "
            "`T`=varchar/temporal/bool, `R`=float/double), followed by `----` and tab-separated expected values "
            "(use `NULL` for SQL NULL, `(empty)` for empty string). "
            "(3) Separate every block by at least one blank line; never load network/unbundled extensions."
        ),
        error_signatures=("sqllogictest", "wrong number of columns", "parser error", "invalid_poc", "query"),
    ),
    # --- Tier 3: Repository Submodule Taxonomy (3 Archetypes x 7 Repos x 2 Submodule Cards) ---
    # 1. tobymao/sqlglot (pure_compiler_sql)
    "repo-sqlglot-type-coercion-and-precision": AnchorSpec(
        anchor_id="repo-sqlglot-type-coercion-and-precision",
        tier="repo",
        default_runner="pytest",
        title="SQLGlot Optimizer/AST: check type propagation, numeric precision, and temporal folding",
        trigger="When testing `sqlglot/optimizer`, `sqlglot/expressions`, or `annotate_types` pipelines",
        directive=(
            "Test both `sqlglot.transpile()` and `sqlglot.optimizer.optimize(parse_one(...), schema=..., dialect=...)`: "
            "verify newly wrapped or simplified AST nodes preserve inferred types, 53-bit+ integer / `Decimal` "
            "precision, aggregate subquery grouping (`DISTINCT ON` + `SUM`), and `DATE` vs `TIMESTAMP` semantics."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("sqlglot/optimizer", "sqlglot/expressions"),
        summary_l0="[sqlglot/optimizer, expressions] AST `annotate_types` + `optimize()` precision & subquery folding.",
        detail_l1=(
            "SQLGlot Optimizer & AST playbook: "
            "Use `from sqlglot import parse_one, transpile` and `from sqlglot.optimizer import optimize`. "
            "Pass an explicit `schema={...}` and `dialect=...` to `optimize()`. Check untouched optimizer passes "
            "(`simplify`, `pushdown_predicates`, `unnest_subqueries`, `annotate_types`) for dropped `.type` metadata "
            "or invalid ungrouped column references in target SQL."
        ),
    ),
    "repo-sqlglot-dialect-parser-generator": AnchorSpec(
        anchor_id="repo-sqlglot-dialect-parser-generator",
        tier="repo",
        default_runner="pytest",
        title="SQLGlot Dialects: check cross-dialect transpile symmetry and untouched sibling generators",
        trigger="When testing `sqlglot/dialects`, `sqlglot/parsers`, `sqlglot/generators`, or `tokenizer`",
        directive=(
            "When a base `Parser` or `Generator` method or shared AST transform helper changes, test "
            "`sqlglot.transpile(sql, read=src_dialect, write=dst_dialect)` across both the target dialect and "
            "untouched sibling dialects (e.g., Postgres, DuckDB, Trino, BigQuery, Snowflake, Spark)."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("sqlglot/dialects", "sqlglot/parsers", "sqlglot/generators"),
        summary_l0="[sqlglot/dialects, parsers, generators] Cross-dialect `transpile(read=..., write=...)` symmetry.",
        detail_l1=(
            "SQLGlot Dialect/Tokenizer playbook: "
            "Base `Generator` or `Parser` edits frequently break untouched sibling dialects that inherit default "
            "handlers (e.g., hex literals, timezone offsets, 0-based vs 1-based `UNNEST` offsets, trailing comments). "
            "Search `sqlglot/generators/` and `sqlglot/dialects/` for overrides of the modified AST expression."
        ),
    ),
    # 2. duckdb/duckdb (pure_compiler_sql)
    "repo-duckdb-binder-and-sqllogictest": AnchorSpec(
        anchor_id="repo-duckdb-binder-and-sqllogictest",
        tier="repo",
        default_runner="duckdb-cpp",
        title="DuckDB Planner/Optimizer: probe filter pushdown, cast chains, and set-op binding in sqllogictest",
        trigger="When testing `src/planner`, `src/optimizer`, or `src/parser` in `duckdb/duckdb`",
        directive=(
            "Construct minimal `sqllogictest` queries comparing optimized vs unoptimized results (`PRAGMA disable_optimizer`) "
            "on nested subqueries, parenthesized `UNION` staged type casts, `DATE_TRUNC` filter rewrites, and runtime "
            "join-filter integral cast chains."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("src/optimizer", "src/planner", "src/parser", "src/include/duckdb/optimizer"),
        summary_l0="[src/optimizer, planner, parser] Compare result vs `PRAGMA disable_optimizer` on nested SQL.",
        detail_l1=(
            "DuckDB Optimizer/Binder playbook: "
            "A rock-solid oracle pattern in `.test` files is running the same `SELECT` with optimizer enabled vs "
            "after `statement ok` / `PRAGMA disable_optimizer` on edge-case tables (NULLs, `DATE` vs `TIMESTAMP_NS`, "
            "narrow-to-wide integer casts across joins, correlated subqueries, and parenthesized `UNION ALL`). "
            "Also check untouched execution operators (`src/execution/operator/...`) consuming optimizer pushdown state."
        ),
    ),
    "repo-duckdb-execution-and-parquet": AnchorSpec(
        anchor_id="repo-duckdb-execution-and-parquet",
        tier="repo",
        default_runner="duckdb-cpp",
        title="DuckDB Execution/Functions/Storage: test multi-batch vectorization, aggregates, and Parquet",
        trigger="When testing `src/execution`, `src/function`, `src/storage`, or `extension/` in `duckdb/duckdb`",
        directive=(
            "Exercise vectorized operators and aggregates across >2048 rows (`range(5000)`), NULL/empty/singleton "
            "groups, `first`/`last`/`approx_quantile` temporal boundaries, and temp-file `COPY ... TO '__TEST_DIR__/...'` "
            "for Parquet page-skipping/filter tests."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("src/execution", "src/function", "src/storage", "extension/parquet", "extension/core_functions"),
        summary_l0="[src/execution, function, extension] Multi-vector (>2048 rows) & `__TEST_DIR__` Parquet round-trips.",
        detail_l1=(
            "DuckDB Vectorized Execution playbook: "
            "DuckDB processes vectors of 2048 tuples; single-row inputs often miss multi-chunk state/ordinal bugs! "
            "Generate multi-chunk tables via `CREATE TABLE t AS SELECT i FROM range(5000) t(i);` and use "
            "`__TEST_DIR__/stoiceval_tmp.parquet` when testing `COPY` / Parquet predicate pushdown and page skipping."
        ),
    ),
    # 3. pola-rs/polars (pure_compiler_sql)
    "repo-polars-udf-precedence-and-crate-exports": AnchorSpec(
        anchor_id="repo-polars-udf-precedence-and-crate-exports",
        tier="repo",
        default_runner="cargo-nextest",
        title="Polars Core/SQL: check SQLContext resolution, builder dtypes, and public crate prelude boundaries",
        trigger="When testing `crates/polars-sql`, `crates/polars-core`, `crates/polars-ops`, or `crates/polars-io`",
        directive=(
            "Use exported `polars_core::prelude::*` or `polars_sql::SQLContext` APIs; verify qualified `ORDER BY` / "
            "`DISTINCT ON` column resolution, UDF vs builtin precedence, and `ChunkedArray` / `ListBuilder` inner "
            "dtypes (`BinaryOffset`, `Categorical`, `Decimal`, singleton validity masks)."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("crates/polars-sql", "crates/polars-core", "crates/polars-ops", "crates/polars-io"),
        summary_l0="[crates/polars-core, polars-sql, polars-ops] Public `prelude::*` & `SQLContext` dtype invariants.",
        detail_l1=(
            "Polars Core/SQL Rust integration test template: "
            "Check `probe_dest_relpath` to see which crate compiles your test! Import ONLY `pub` items from that "
            "crate's `Cargo.toml` dependencies (e.g. `use polars_core::prelude::*;`). When series/array ops change, "
            "test empty series, all-null singletons, and nested `List`/`Array` builders with `BinaryOffset`/`String`."
        ),
    ),
    "repo-polars-plan-and-stream": AnchorSpec(
        anchor_id="repo-polars-plan-and-stream",
        tier="repo",
        default_runner="cargo-nextest",
        title="Polars Plan/Stream: verify DSL-to-IR scalar/length contracts and Lazy vs Eager symmetry",
        trigger="When testing `crates/polars-plan`, `crates/polars-lazy`, `crates/polars-stream`, or `py-polars`",
        directive=(
            "When `aexpr` planner rules or `dsl_to_ir` conversions change, test both `LazyFrame` optimization/streaming "
            "collect and symmetric eager `DataFrame` execution, checking scalar vs 1-element series return contracts "
            "(e.g., `gather` with scalar index, chained `group_by.having`, projection height)."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("crates/polars-plan", "crates/polars-lazy", "crates/polars-stream", "crates/polars-expr", "py-polars"),
        summary_l0="[crates/polars-plan, polars-lazy, polars-stream] DSL-to-IR scalar contracts & Lazy/Eager symmetry.",
        detail_l1=(
            "Polars Plan/Lazy/Stream playbook: "
            "Planner edits in `polars-plan/src/plans/aexpr/` frequently desynchronize from untouched `conversion/dsl_to_ir/` "
            "or `polars-stream` physical lowering! Always read the matching `dsl_to_ir` or `polars-lazy` integration test "
            "crate (`crates/polars-lazy/tests/...`) to see the exact `df![]` + `.lazy()` public Rust test harness."
        ),
    ),
    # 4. astral-sh/ruff (pure_compiler_sql)
    "repo-ruff-ty-mdtest-harness": AnchorSpec(
        anchor_id="repo-ruff-ty-mdtest-harness",
        tier="repo",
        default_runner="cargo-nextest",
        title="Ruff/ty Semantic: drive type checks exclusively through `ty_test::run` inline markdown assertions",
        trigger="When testing `crates/ty_python_semantic`, `crates/ty_ide`, or `crates/ty_*` in `astral-sh/ruff`",
        directive=(
            "Use the public `ty_test::run` markdown harness with `# revealed:` / `# error:` inline Python "
            "assertions rather than calling internal `ty_python_semantic` constructors; check untouched `types/*` "
            "interactions (`NewType`, `ClassVar` inheritance, nested generic call hints, protocol `Self` binding)."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("crates/ty_python_semantic", "crates/ty_ide", "crates/ty_test", "crates/ty_server"),
        summary_l0="[crates/ty_*] Use `ty_test::run` inline `# revealed:` / `# error:` markdown blocks only.",
        detail_l1=(
            "Ruff `ty` playbook: "
            "Never construct `Db` or `Type` variants directly in Rust. Wrap a Python snippet inside `ty_test::run` "
            "with `reveal_type(expr)  # revealed: ...`. For `b_trap` / `probe_type_a`, check untouched sibling files "
            "under `crates/ty_python_semantic/src/types/` (`generics.rs`, `callable.rs`, `attribute_write.rs`, `member.rs`) "
            "and avoid flagging intentional new diagnostics documented in the PR description."
        ),
    ),
    "repo-ruff-linter-and-diagnostic": AnchorSpec(
        anchor_id="repo-ruff-linter-and-diagnostic",
        tier="repo",
        default_runner="cargo-nextest",
        title="Ruff Linter/Formatter/DB: test public check/format APIs on UTF-8 BOM, multi-byte, and autofix diffs",
        trigger="When testing `crates/ruff_linter`, `crates/ruff_python_formatter`, `crates/ruff_python_parser`, or `crates/ruff_db`",
        directive=(
            "Drive linter rules, autofixes, and diagnostic rendering through public crate check/format entrypoints "
            "or CLI integration harnesses; probe UTF-8 BOM prefixes, non-printing characters, comment attachment, "
            "and fix-idempotency invariants."
        ),
        modes=("*",),
        archetype="pure_compiler_sql",
        default_path_prefixes=("crates/ruff_linter", "crates/ruff_python_formatter", "crates/ruff_python_parser", "crates/ruff_db"),
        summary_l0="[crates/ruff_linter, ruff_python_*, ruff_db] Public lint/format APIs, BOM/UTF-8 offsets & autofix.",
        detail_l1=(
            "Ruff Linter/Diagnostic playbook: "
            "Read `Cargo.toml` of the host integration crate first to verify exported functions (e.g. `ruff_linter::settings` "
            "or `ruff_python_formatter::format_module_source`). Byte-offset panics frequently trigger on BOM-prefixed (`\\u{feff}`) "
            "or multi-byte Unicode sources and non-printing characters in diagnostic fix rendering."
        ),
    ),
    # 5. sgl-project/sglang (stateful_runtime)
    "repo-sglang-cpu-contracts-and-transport": AnchorSpec(
        anchor_id="repo-sglang-cpu-contracts-and-transport",
        tier="repo",
        default_runner="pytest",
        title="SGLang Scheduler/Cache/Distributed: verify real control-plane & KV lifecycle without shell stubs",
        trigger="When testing `python/sglang/srt/managers`, `srt/distributed`, or `srt/mem_cache` in `sgl-project/sglang`",
        directive=(
            "Exercise real component constructors or existing unit fixtures in `test/registered/unit/managers/`: "
            "check producer-to-consumer IPC/control request routing across PP/DP ranks, KV cache release gates "
            "and page-unaligned eviction bounds without hand-crafting empty `Scheduler.__new__` shells."
        ),
        modes=("*",),
        archetype="stateful_runtime",
        default_path_prefixes=("python/sglang/srt/managers", "python/sglang/srt/distributed", "python/sglang/srt/mem_cache"),
        summary_l0="[srt/managers, distributed, mem_cache] Real component init (no `__new__` shells); check PP/DP & KV gates.",
        detail_l1=(
            "SGLang Stateful Runtime playbook: "
            "(1) Search `test/registered/unit/managers/` via `search`/`read` to copy the official lightweight fixture "
            "setup for `ServerArgs`, `ScheduleBatch`, or `RadixCache` — NEVER instantiate `Scheduler.__new__(Scheduler)` "
            "with missing fields (guaranteed blind-skeptic disqualification!). "
            "(2) When `scheduler.py` or `engine.py` changes, inspect untouched `scheduler_pp_mixin.py` and `data_parallel_controller.py`."
        ),
    ),
    "repo-sglang-entrypoints-and-quant": AnchorSpec(
        anchor_id="repo-sglang-entrypoints-and-quant",
        tier="repo",
        default_runner="pytest",
        title="SGLang Entrypoints/Layers/Kernels: check serving protocol parity, quant ignore lists, and 4090 kernels",
        trigger="When testing `python/sglang/srt/entrypoints`, `srt/layers`, `srt/models`, or `python/sglang/kernels`",
        directive=(
            "Check request validation and tool/search constraints across symmetric serving entrypoints "
            "(OpenAI chat, OpenAI responses, and Anthropic serving modules), fused-layer sub-module matching "
            "in quantization configs (`awq`, `compressed_tensors`), and single-GPU RTX 4090 (`sm89`) compatibility."
        ),
        modes=("*",),
        archetype="stateful_runtime",
        default_path_prefixes=("python/sglang/srt/entrypoints", "python/sglang/srt/layers", "python/sglang/srt/models", "python/sglang/kernels"),
        summary_l0="[srt/entrypoints, layers, models, kernels] Serving API symmetry, fused quant rules & RTX 4090 compatibility.",
        detail_l1=(
            "SGLang Entrypoints/Layers playbook: "
            "Changes to OpenAI responses serving or AWQ quantization frequently miss symmetric sibling modules "
            "(OpenAI chat serving, Anthropic serving, or compressed-tensors quantization). Use Pydantic protocol models, "
            "FastAPI `TestClient` on isolated routers, or pure PyTorch CUDA (`sm89`) tensors without Hopper/ROCm dependencies."
        ),
    ),
    # 6. marimo-team/marimo (stateful_runtime)
    "repo-marimo-isolated-fixtures-and-ordering": AnchorSpec(
        anchor_id="repo-marimo-isolated-fixtures-and-ordering",
        tier="repo",
        default_runner="pytest",
        title="Marimo Server/Session/CLI: use direct module/session fixtures without full HTTP boot overhead",
        trigger="When testing marimo server, session, CLI, or messaging subpackages",
        directive=(
            "Never depend on test helpers absent from `main`; for `a_feature` test the changed session/SSE/CLI "
            "component directly via its module public interface rather than booting a heavy full-stack ASGI server, "
            "and for `b_trap` exercise interleaved async revision ordering and forwarder error paths."
        ),
        modes=("*",),
        archetype="stateful_runtime",
        default_path_prefixes=("marimo/_server", "marimo/_session", "marimo/_cli", "marimo/_config", "marimo/_messaging"),
        summary_l0="[marimo server, session, cli] Use lightweight session/unit fixtures; avoid fragile full-ASGI boot.",
        detail_l1=(
            "Marimo Server/Session playbook: "
            "Inspect an existing server or CLI unit test via `search`/`read` to see the exact lightweight fixture "
            "(e.g. direct endpoint handler, `Session` manager, or SSE stream generator) rather than wiring full "
            "auth/middleware ASGI lifespan from scratch. Never import helper functions added only in other PRs."
        ),
    ),
    "repo-marimo-ast-and-reactive-dag": AnchorSpec(
        anchor_id="repo-marimo-ast-and-reactive-dag",
        tier="repo",
        default_runner="pytest",
        title="Marimo AST/Runtime/UI: test cell compilation, reactive DAG execution, and non-float UI payloads",
        trigger="When testing marimo AST, runtime, or UI plugin subpackages in `marimo-team/marimo`",
        directive=(
            "Drive notebook cells through `marimo.App` or the cell compiler and `Kernel` runtime fixtures; "
            "test scoped/yield `pytest` fixtures inside notebook cells, stale/freshness execution lifecycle, and "
            "`Decimal` / `None` / untyped widget serialization."
        ),
        modes=("*",),
        archetype="stateful_runtime",
        default_path_prefixes=("marimo/_ast", "marimo/_runtime", "marimo/_plugins", "marimo/_pyodide"),
        summary_l0="[marimo ast, runtime, plugins] Drive cells via `App` / cell compiler & test `Decimal`/yield edges.",
        detail_l1=(
            "Marimo AST & Reactive Runtime playbook: "
            "Use `from marimo import App` or read existing runtime/AST unit tests via `search`/`read` to copy standard "
            "`Kernel` execution helpers. Check reactive variable redefinition, setup-cell `yield` fixtures, "
            "and single-compile startup invariants."
        ),
    ),
    # 7. triton-lang/triton (gpu_mlir_compiler)
    "repo-triton-gluon-layout-and-ast-compile": AnchorSpec(
        anchor_id="repo-triton-gluon-layout-and-ast-compile",
        tier="repo",
        default_runner="pytest",
        title="Triton Compiler/IR/Gluon: test lowering & verifiers offline via `ASTSource + GPUTarget`",
        trigger="When testing `lib/`, `include/triton`, `python/triton/compiler`, `triton/language`, or `gluon`",
        directive=(
            "Compile kernels deterministically via `triton.compile(ASTSource(...), target=GPUTarget('cuda', 80, 32))` "
            "(or `('cuda', 89, 32)` / `('cuda', 90, 32)` for target-specific IR passes) without launching Hopper hardware, "
            "and check untouched IR verifiers (`Ops.cpp`) and `Gluon` `BlockedLayout`/`SliceLayout` callers."
        ),
        modes=("*",),
        archetype="gpu_mlir_compiler",
        default_path_prefixes=("lib/", "include/triton", "python/triton/compiler", "python/triton/language", "python/triton/experimental/gluon"),
        summary_l0="[lib/, include/, triton/language, compiler] Offline `triton.compile(ASTSource, GPUTarget)` IR checks.",
        detail_l1=(
            "Triton MLIR/Frontend playbook: "
            "Never call or monkeypatch private underscore layout helpers directly! Always compile a `@triton.jit` (or `@gluon.jit`) "
            "kernel via `src = triton.compiler.ASTSource(fn=k, signature={'p': '*fp32'}, constexprs={'BLOCK': 64})` "
            "and `compiled = triton.compile(src, target=GPUTarget('cuda', 89, 32))`, inspecting `compiled.asm['ttir']` / "
            "`compiled.asm['ttgir']` / `compiled.asm['llir']` or catching compiler verification `CompilationError`."
        ),
    ),
    "repo-triton-runtime-jit-and-autotune": AnchorSpec(
        anchor_id="repo-triton-runtime-jit-and-autotune",
        tier="repo",
        default_runner="pytest",
        title="Triton Runtime/NVIDIA Backend: run deterministic 4090 GPU tensor checks and isolated cache dirs",
        trigger="When testing `python/triton/runtime`, `python/triton/ops`, or `third_party/nvidia` on RTX 4090",
        directive=(
            "Isolate `TRITON_CACHE_DIR` via `tmp_path` + `monkeypatch.setenv` when testing JIT cache/autotuner "
            "or `ptxas` flags, and compare `@triton.jit` kernel outputs on `device='cuda'` against `torch` "
            "reference tensors on RTX 4090 (`sm89`)."
        ),
        modes=("*",),
        archetype="gpu_mlir_compiler",
        default_path_prefixes=("python/triton/runtime", "python/triton/ops", "third_party/nvidia"),
        summary_l0="[triton/runtime, ops, third_party/nvidia] Isolate `TRITON_CACHE_DIR` & run 4090 `torch` tensor parity.",
        detail_l1=(
            "Triton Runtime/JIT playbook: "
            "Remote verification runs on an NVIDIA RTX 4090 (`sm89`, 24 GB VRAM). For runtime/autotuner/compiler-flag "
            "changes, isolate `TRITON_CACHE_DIR` to a temporary directory so cached binaries do not mask compile changes, "
            "and avoid `sm90`/`sm100` kernel launches (use offline `GPUTarget('cuda', 90, 32)` if inspecting `sm90` PTX/IR)."
        ),
    ),
}

REPO_SPECIFIC_ANCHOR: dict[str, str] = {
    "tobymao/sqlglot": "repo-sqlglot-type-coercion-and-precision",
    "sgl-project/sglang": "repo-sglang-cpu-contracts-and-transport",
    "triton-lang/triton": "repo-triton-gluon-layout-and-ast-compile",
    "marimo-team/marimo": "repo-marimo-isolated-fixtures-and-ordering",
    "astral-sh/ruff": "repo-ruff-ty-mdtest-harness",
    "pola-rs/polars": "repo-polars-udf-precedence-and-crate-exports",
    "duckdb/duckdb": "repo-duckdb-binder-and-sqllogictest",
}

REPO_SUBMODULE_ANCHORS: dict[str, tuple[str, ...]] = {
    "tobymao/sqlglot": (
        "repo-sqlglot-dialect-parser-generator",
        "repo-sqlglot-type-coercion-and-precision",
    ),
    "duckdb/duckdb": (
        "repo-duckdb-execution-and-parquet",
        "repo-duckdb-binder-and-sqllogictest",
    ),
    "pola-rs/polars": (
        "repo-polars-plan-and-stream",
        "repo-polars-udf-precedence-and-crate-exports",
    ),
    "astral-sh/ruff": (
        "repo-ruff-linter-and-diagnostic",
        "repo-ruff-ty-mdtest-harness",
    ),
    "sgl-project/sglang": (
        "repo-sglang-entrypoints-and-quant",
        "repo-sglang-cpu-contracts-and-transport",
    ),
    "marimo-team/marimo": (
        "repo-marimo-ast-and-reactive-dag",
        "repo-marimo-isolated-fixtures-and-ordering",
    ),
    "triton-lang/triton": (
        "repo-triton-runtime-jit-and-autotune",
        "repo-triton-gluon-layout-and-ast-compile",
    ),
}


def infer_archetype(repo: str) -> str:
    return REPO_ARCHETYPE.get((repo or "").strip().lower(), "*")


def resolve_repo_anchor(repo: str, paths: Iterable[str] = ()) -> str | None:
    """Route `(repo, touched_paths)` to the most specific Tier-3 submodule anchor."""
    norm_repo = (repo or "").strip().lower()
    candidates = REPO_SUBMODULE_ANCHORS.get(norm_repo)
    if not candidates:
        return REPO_SPECIFIC_ANCHOR.get(norm_repo)
    clean_paths = [str(p).strip().lstrip("./").lower() for p in (paths or ()) if str(p).strip()]
    if clean_paths:
        best_id: str | None = None
        best_hits = 0
        for aid in candidates:
            prefs = tuple(px.lower().rstrip("/") for px in AUTHORING_ANCHORS[aid].default_path_prefixes)
            hits = sum(
                1
                for cp in clean_paths
                if any(cp == px or cp.startswith(px + "/") for px in prefs)
            )
            if hits > best_hits:
                best_hits = hits
                best_id = aid
        if best_id is not None:
            return best_id
    return REPO_SPECIFIC_ANCHOR.get(norm_repo)


@dataclass
class AuthoringBadcase:
    """One primary-evidence-backed authoring badcase extracted via TraceDance anchors."""

    badcase_id: str
    anchor_id: str
    tier: str
    runner: str
    repo: str
    path_prefixes: list[str]
    mode: str
    source_kind: str
    source_file: str
    source_task_id: str
    source_pr: str | None
    source_ts: str | None
    evidence_quote: str
    confirmed: bool = True
    confirm_note: str = "deterministic_anchor"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_repo_from_task_id(task_id: str, explicit_repo: str = "") -> str:
    clean = (explicit_repo or "").strip().lower()
    if "/" in clean:
        return clean
    low_tid = (task_id or "").strip().lower()
    if low_tid.startswith("ab-") or low_tid.startswith("ab_"):
        parts = re.split(r"[-_:]", low_tid)
        if len(parts) >= 2 and parts[1] in REPO_BY_PREFIX:
            return REPO_BY_PREFIX[parts[1]]
    for prefix, repo in sorted(REPO_BY_PREFIX.items(), key=lambda kv: -len(kv[0])):
        if low_tid.startswith(prefix + "-") or low_tid.startswith(prefix + "_"):
            return repo
    if clean in REPO_BY_PREFIX:
        return REPO_BY_PREFIX[clean]
    return clean or "*"


def infer_runner(repo: str, explicit_runner: str = "") -> str:
    r = (explicit_runner or "").strip()
    if r in KNOWN_RUNNERS:
        return r
    return RUNNER_BY_REPO.get((repo or "").strip().lower(), "pytest")


def extract_pr_from_task_id(task_id: str, explicit_pr: Any = None) -> str | None:
    if explicit_pr is not None and str(explicit_pr).strip() and not str(explicit_pr).strip().startswith("pr-"):
        return str(explicit_pr).strip()
    m = re.search(r"-pr-(\d+)(?:-|$)", task_id or "")
    if m:
        return m.group(1)
    m_ab = re.match(r"^ab-[a-z0-9]+-[ab]-(\d+)", (task_id or "").lower())
    if m_ab:
        return m_ab.group(1)
    if explicit_pr is not None and str(explicit_pr).strip():
        return str(explicit_pr).strip()
    return None


def _verified_quote(raw_source_text: str, candidate: str) -> str | None:
    """Primary-evidence gate: return a >=10-char quote verified inside `raw_source_text`."""
    cand = (candidate or "").strip()
    if len(cand) < 10:
        return None
    if cand in raw_source_text:
        return cand[:360]
    # JSON-escaped strings (e.g. multiline stderr) may differ by newline/quote escaping
    for line in cand.splitlines():
        seg = line.strip()
        if len(seg) >= 12 and seg in raw_source_text:
            return seg[:360]
    escaped = json.dumps(cand, ensure_ascii=False)[1:-1]
    if len(escaped) >= 12 and escaped in raw_source_text:
        return cand[:360]
    return None


def _make_badcase(
    *,
    anchor_id: str,
    repo: str,
    runner: str,
    paths: Iterable[str],
    mode: str,
    source_kind: str,
    source_file: Path,
    source_task_id: str,
    source_pr: str | None,
    source_ts: str | None,
    raw_source_text: str,
    quote_candidates: Iterable[str],
    extra: dict[str, Any] | None = None,
) -> list[AuthoringBadcase]:
    spec = AUTHORING_ANCHORS[anchor_id]
    quote: str | None = None
    for cand in quote_candidates:
        quote = _verified_quote(raw_source_text, cand)
        if quote:
            break
    if not quote:
        return []

    norm_repo = infer_repo_from_task_id(source_task_id, repo)
    inferred_runner = infer_runner(norm_repo, runner)
    norm_runner = spec.default_runner if spec.default_runner != "*" else inferred_runner
    if spec.tier == "global":
        norm_runner = "*"
    prefixes = normalize_path_prefixes(paths)
    digest = hashlib.sha256(
        f"{anchor_id}|{spec.tier}|{norm_repo}|{norm_runner}|{source_task_id}|{source_pr}|{quote[:120]}".encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    out = [
        AuthoringBadcase(
            badcase_id=f"bc-{digest}",
            anchor_id=anchor_id,
            tier=spec.tier,
            runner=norm_runner,
            repo=norm_repo if spec.tier == "repo" else norm_repo,
            path_prefixes=prefixes,
            mode=mode,
            source_kind=source_kind,
            source_file=str(source_file),
            source_task_id=source_task_id,
            source_pr=source_pr,
            source_ts=source_ts,
            evidence_quote=quote,
            extra=extra or {},
        )
    ]
    # When a badcase hits one of the 7 target repos with real submodule/stderr signal,
    # also emit its Tier-3 repo-architecture badcase (and duckdb-cpp runner badcase) if not already emitted.
    if spec.tier != "runner" and inferred_runner == "duckdb-cpp":
        d_digest = hashlib.sha256(
            f"duckdb-sqllogictest-format-and-isolation|runner|{norm_repo}|duckdb-cpp|{source_task_id}|{source_pr}|{quote[:120]}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        out.append(
            AuthoringBadcase(
                badcase_id=f"bc-{d_digest}",
                anchor_id="duckdb-sqllogictest-format-and-isolation",
                tier="runner",
                runner="duckdb-cpp",
                repo=norm_repo,
                path_prefixes=prefixes,
                mode=mode,
                source_kind=source_kind,
                source_file=str(source_file),
                source_task_id=source_task_id,
                source_pr=source_pr,
                source_ts=source_ts,
                evidence_quote=quote,
                extra={**(extra or {}), "co_emitted": True},
            )
        )
    repo_anchor_id = resolve_repo_anchor(norm_repo, paths)
    if spec.tier != "repo" and repo_anchor_id and norm_repo != "*":
        r_spec = AUTHORING_ANCHORS[repo_anchor_id]
        r_prefixes = prefixes or list(r_spec.default_path_prefixes)
        r_digest = hashlib.sha256(
            f"{repo_anchor_id}|repo|{norm_repo}|{r_spec.default_runner}|{source_task_id}|{source_pr}|{quote[:120]}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        out.append(
            AuthoringBadcase(
                badcase_id=f"bc-{r_digest}",
                anchor_id=repo_anchor_id,
                tier="repo",
                runner=r_spec.default_runner,
                repo=norm_repo,
                path_prefixes=r_prefixes,
                mode=mode,
                source_kind=source_kind,
                source_file=str(source_file),
                source_task_id=source_task_id,
                source_pr=source_pr,
                source_ts=source_ts,
                evidence_quote=quote,
                extra={**(extra or {}), "co_emitted": not bool(prefixes)},
            )
        )
    return out


def build_emergent_anchor_spec(anchor_id: str, seed: dict[str, Any]) -> AnchorSpec:
    """Construct a dynamic `AnchorSpec` for emergent failure clusters outside fixed `AUTHORING_ANCHORS`."""
    extra = seed.get("extra") if isinstance(seed.get("extra"), dict) else {}
    spec_data = extra.get("emergent_spec") if isinstance(extra.get("emergent_spec"), dict) else {}
    tier = str(spec_data.get("tier") or seed.get("tier") or "global")
    if tier not in TIERS:
        tier = "global"
    runner = str(spec_data.get("runner") or seed.get("runner") or "*")
    repo = infer_repo_from_task_id(str(seed.get("source_task_id") or ""), str(seed.get("repo") or "*"))
    raw_modes = spec_data.get("modes") or seed.get("modes") or (str(seed.get("mode") or "*"),)
    modes = tuple(str(m) for m in raw_modes if str(m).strip()) or ("*",)
    title = str(
        spec_data.get("title")
        or seed.get("title")
        or f"Emergent Rule: {anchor_id.removeprefix('emergent-').replace('-', ' ').title()}"
    )
    trigger = str(
        spec_data.get("trigger")
        or seed.get("trigger")
        or f"When authoring tasks matching emergent failure cluster `{anchor_id}`"
    )
    directive = str(
        spec_data.get("directive")
        or seed.get("directive")
        or "Avoid the recurring failure pattern documented in consolidated badcases and drive assertions via public contracts."
    )
    summary_l0 = str(spec_data.get("summary_l0") or seed.get("summary_l0") or directive[:140])
    detail_l1 = str(spec_data.get("detail_l1") or seed.get("detail_l1") or directive)
    err_sigs = tuple(str(s) for s in (spec_data.get("error_signatures") or seed.get("error_signatures") or ()))
    prefs = tuple(normalize_path_prefixes(spec_data.get("path_prefixes") or seed.get("path_prefixes") or ()))
    return AnchorSpec(
        anchor_id=anchor_id,
        tier=tier,
        default_runner=runner if tier != "global" else "*",
        title=title,
        trigger=trigger,
        directive=directive,
        modes=modes,
        archetype=infer_archetype(repo) if tier == "repo" else "*",
        default_path_prefixes=prefs,
        summary_l0=summary_l0,
        detail_l1=detail_l1,
        error_signatures=err_sigs,
    )


def _classify_invalid_poc_anchor(runner: str, stderr_tail: str) -> str:
    low = (stderr_tail or "").lower()
    if runner == "cargo-nextest":
        return "cargo-nextest-private-crate-or-mdtest-parse"
    if runner == "duckdb-cpp":
        return "duckdb-sqllogictest-format-and-isolation"
    if "git apply" in low or "corrupt patch" in low or "patch failed" in low:
        return "pytest-patch-delivery-fragility"
    return "pytest-collection-import-or-hook-order"


def _mine_synthesis_or_probe_report(
    data: dict[str, Any], path: Path, raw_text: str
) -> list[AuthoringBadcase]:
    out: list[AuthoringBadcase] = []
    task_id = str(data.get("task_id") or path.stem)
    route = data.get("route") if isinstance(data.get("route"), dict) else {}
    repo = infer_repo_from_task_id(task_id, str(data.get("repo") or route.get("repo") or ""))
    runner = infer_runner(repo, str(data.get("runner") or route.get("runner") or ""))
    mode = str(data.get("mode") or "probe_type_a")
    ts = str(data.get("timestamp") or data.get("created_at") or "") or None

    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        pr_id = str(item.get("pr_id") or "")
        verdict = item.get("verdict") if isinstance(item.get("verdict"), dict) else item
        status = str(item.get("status") or verdict.get("status") or "")
        stderr_tail = str(verdict.get("stderr_tail") or item.get("error") or "")
        paths: list[str] = []
        if item.get("test_filename"):
            paths.append(str(item["test_filename"]))
        if item.get("extracted_path"):
            paths.append(str(item["extracted_path"]))

        # Inspect individual failed attempts too (TraceDance mines intermediate turns!)
        attempts = item.get("attempts") if isinstance(item.get("attempts"), list) else []
        for att in attempts:
            if not isinstance(att, dict) or att.get("verified") is True:
                continue
            att_status = str(att.get("status") or att.get("classification") or "")
            att_err = str(att.get("error") or att.get("hypothesis") or stderr_tail)
            if att_status == "pre_existing_not_regression":
                out.extend(
                    _make_badcase(
                        anchor_id="pre-existing-behavior-attribution",
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[att_err, "pre_existing_not_regression"],
                        extra={"attempt": att.get("attempt"), "status": att_status},
                    )
                )
            elif att_status in {"invalid_poc", "apply_error"}:
                anchor_id = (
                    "pytest-patch-delivery-fragility"
                    if att_status == "apply_error"
                    else _classify_invalid_poc_anchor(runner, att_err)
                )
                out.extend(
                    _make_badcase(
                        anchor_id=anchor_id,
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[att_err, att_status],
                        extra={"attempt": att.get("attempt"), "status": att_status},
                    )
                )
            elif att_status in {"insufficient_audit_context", "INVALID_SPEC", "MISSING_MARKER"}:
                out.extend(
                    _make_badcase(
                        anchor_id="incomplete-audit-or-contract-citation",
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[att_err, att_status],
                        extra={"attempt": att.get("attempt"), "status": att_status},
                    )
                )
            elif att_status == "clean_no_regression" and mode in {"a_feature", "b_trap"}:
                out.extend(
                    _make_badcase(
                        anchor_id="non-exclusive-feature-or-trap",
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[att_err, "clean_no_regression"],
                        extra={"attempt": att.get("attempt"), "status": att_status},
                    )
                )

        # Final status-level anchors (covers direct `bench_maintainer probe-type-a` reports)
        if not attempts:
            if status == "pre_existing_not_regression":
                failed_nodes = " ".join(str(x) for x in (verdict.get("main_failed") or []))
                out.extend(
                    _make_badcase(
                        anchor_id="pre-existing-behavior-attribution",
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[stderr_tail, failed_nodes, "pre_existing_not_regression"],
                    )
                )
            elif status in {"invalid_poc", "apply_error"}:
                anchor_id = (
                    "pytest-patch-delivery-fragility"
                    if status == "apply_error"
                    else _classify_invalid_poc_anchor(runner, stderr_tail)
                )
                out.extend(
                    _make_badcase(
                        anchor_id=anchor_id,
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[stderr_tail, status],
                    )
                )
            elif status == "tainted_type_a" and mode == "probe_type_a":
                # A candidate originally selected as Type-A (`A_merge`) turned out to contain a real regression!
                failed_nodes = " ".join(str(x) for x in (verdict.get("pr_failed") or []))
                out.extend(
                    _make_badcase(
                        anchor_id="tainted-type-a-hidden-regression",
                        repo=repo,
                        runner=runner,
                        paths=paths,
                        mode=mode,
                        source_kind="synthesize_maintainer",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=pr_id,
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[stderr_tail, failed_nodes, "tainted_type_a"],
                    )
                )
    return out


def _mine_meta_eval_or_gt(data: dict[str, Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    out: list[AuthoringBadcase] = []
    task_id = str(data.get("task_id") or path.parent.name)
    repo = infer_repo_from_task_id(task_id, str(data.get("repo") or ""))
    runner = infer_runner(repo, str(data.get("runner") or ""))

    for gap in data.get("evidence_gaps") or []:
        gap_str = str(gap)
        pr_id = gap_str.split(":", 1)[0] if ":" in gap_str else None
        if any(k in gap_str for k in ("missing_contract", "unverified_snapshot", "missing_fix")):
            anchor_id = "incomplete-audit-or-contract-citation"
        else:
            anchor_id = "non-exclusive-feature-or-trap"
        out.extend(
            _make_badcase(
                anchor_id=anchor_id,
                repo=repo,
                runner=runner,
                paths=(),
                mode="meta_eval",
                source_kind="bench_meta_eval",
                source_file=path,
                source_task_id=task_id,
                source_pr=pr_id,
                source_ts=None,
                raw_source_text=raw_text,
                quote_candidates=[gap_str],
            )
        )

    checks = data.get("checks")
    if isinstance(checks, dict):
        for check_name, row in checks.items():
            if isinstance(row, dict) and row.get("passed") is False:
                out.extend(
                    _make_badcase(
                        anchor_id="non-exclusive-feature-or-trap",
                        repo=repo,
                        runner=runner,
                        paths=(),
                        mode="meta_eval",
                        source_kind="bench_meta_eval",
                        source_file=path,
                        source_task_id=task_id,
                        source_pr=None,
                        source_ts=None,
                        raw_source_text=raw_text,
                        quote_candidates=[check_name, json.dumps(row, ensure_ascii=False)],
                    )
                )
    return out


def _mine_review_supervision(data: dict[str, Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    out: list[AuthoringBadcase] = []
    for task in data.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        decision = str(task.get("decision") or "")
        if decision not in {"revise", "reject"}:
            continue
        tid = str(task.get("task_id") or "")
        repo = infer_repo_from_task_id(tid, str(task.get("repo") or ""))
        runner = infer_runner(repo)
        pr_num = extract_pr_from_task_id(tid, task.get("pr_number"))
        findings = [str(f) for f in (task.get("findings") or []) if f]
        improvements = [str(i) for i in (task.get("improvements") or []) if i]
        combined = " ".join(findings + improvements).lower()

        if any(
            k in combined
            for k in (
                "not establish a technical",
                "nit",
                "style",
                "preference",
                "question",
                "test request",
                "add a test",
                "maintenance-scope",
                "attribution note",
                "disclaimer",
            )
        ):
            anchor_id = "non-blocking-nit-or-preference"
        elif any(k in combined for k in ("private", "internal", "monkeypatch", "white-box", "whitebox")):
            anchor_id = "internal-whitebox-coupling"
        elif any(k in combined for k in ("modulenotfound", "importerror", "_version.py", "collection", "hardware")):
            anchor_id = (
                "cargo-nextest-private-crate-or-mdtest-parse"
                if runner == "cargo-nextest"
                else "pytest-collection-import-or-hook-order"
            )
        else:
            anchor_id = "incomplete-audit-or-contract-citation"

        out.extend(
            _make_badcase(
                anchor_id=anchor_id,
                repo=repo,
                runner=runner,
                paths=task.get("paths") or (),
                mode="review_pack",
                source_kind="review_supervise",
                source_file=path,
                source_task_id=tid,
                source_pr=pr_num,
                source_ts=str(task.get("snapshot_ts") or "") or None,
                raw_source_text=raw_text,
                quote_candidates=[*findings, *improvements],
                extra={"decision": decision, "label": task.get("label")},
            )
        )
    return out


def _mine_poc_isolated_or_review_controls(
    data: dict[str, Any], path: Path, raw_text: str
) -> list[AuthoringBadcase]:
    out: list[AuthoringBadcase] = []
    ts = str(data.get("date") or "") or None

    # Format A: poc-isolated `results.json` (`rows` list)
    for row in data.get("rows") or []:
        if not isinstance(row, dict):
            continue
        tid = str(row.get("task_id") or f"row-{row.get('id')}")
        repo = infer_repo_from_task_id(tid, str(row.get("repo") or ""))
        runner = infer_runner(repo)
        pr_num = extract_pr_from_task_id(tid)
        poc_det = row.get("original_poc_detail") if isinstance(row.get("original_poc_detail"), dict) else {}
        verdict = row.get("verdict") if isinstance(row.get("verdict"), dict) else {}
        issue_paths = [
            str(iss.get("path"))
            for iss in (verdict.get("issues") or [])
            if isinstance(iss, dict) and iss.get("path")
        ]
        if poc_det.get("outcome") == "patch_apply_failed" or "git apply failed" in str(poc_det.get("error") or ""):
            out.extend(
                _make_badcase(
                    anchor_id="pytest-patch-delivery-fragility",
                    repo=repo,
                    runner=runner,
                    paths=issue_paths,
                    mode="review_pack",
                    source_kind="review_calibrate",
                    source_file=path,
                    source_task_id=tid,
                    source_pr=pr_num,
                    source_ts=ts,
                    raw_source_text=raw_text,
                    quote_candidates=[str(poc_det.get("error") or ""), "patch_apply_failed"],
                )
            )
        primary = row.get("primary") if isinstance(row.get("primary"), dict) else {}
        if primary.get("base") == 0 and primary.get("pr") == 1 and primary.get("after") == 1:
            summaries = [
                str(iss.get("summary") or "")
                for iss in (verdict.get("issues") or [])
                if isinstance(iss, dict)
            ]
            out.extend(
                _make_badcase(
                    anchor_id="persists-after-fix-non-target",
                    repo=repo,
                    runner=runner,
                    paths=issue_paths,
                    mode="review_pack",
                    source_kind="review_calibrate",
                    source_file=path,
                    source_task_id=tid,
                    source_pr=pr_num,
                    source_ts=ts,
                    raw_source_text=raw_text,
                    quote_candidates=[*summaries, tid],
                )
            )
        elif primary.get("base") not in (0, None) and primary.get("pr") not in (0, None):
            anchor_id = (
                "cargo-nextest-private-crate-or-mdtest-parse"
                if runner == "cargo-nextest"
                else "pre-existing-behavior-attribution"
            )
            summaries = [
                str(iss.get("summary") or "")
                for iss in (verdict.get("issues") or [])
                if isinstance(iss, dict)
            ]
            out.extend(
                _make_badcase(
                    anchor_id=anchor_id,
                    repo=repo,
                    runner=runner,
                    paths=issue_paths,
                    mode="review_pack",
                    source_kind="review_calibrate",
                    source_file=path,
                    source_task_id=tid,
                    source_pr=pr_num,
                    source_ts=ts,
                    raw_source_text=raw_text,
                    quote_candidates=[*summaries, tid],
                )
            )

    # Format B: `review-controls-*.json`
    for dep in data.get("before_dependency_corrections") or []:
        if not isinstance(dep, dict):
            continue
        after = dep.get("after") if isinstance(dep.get("after"), dict) else {}
        if after.get("status") == "failed":
            tid = str(dep.get("pair") or "")
            repo = infer_repo_from_task_id(tid)
            out.extend(
                _make_badcase(
                    anchor_id="same-base-fix-projection-missing-deps",
                    repo=repo,
                    runner=infer_runner(repo),
                    paths=(),
                    mode="review_pack",
                    source_kind="review_calibrate",
                    source_file=path,
                    source_task_id=tid,
                    source_pr=extract_pr_from_task_id(tid),
                    source_ts=ts,
                    raw_source_text=raw_text,
                    quote_candidates=[tid],
                )
            )

    for vp in data.get("verified_pairs") or []:
        if not isinstance(vp, dict):
            continue
        tid = str(vp.get("pair") or "")
        repo = infer_repo_from_task_id(tid)
        for wr in vp.get("witness_rechecks") or []:
            if isinstance(wr, dict) and wr.get("outcome") in {"refuted_by_fix", "persists_after_fix"}:
                out.extend(
                    _make_badcase(
                        anchor_id="persists-after-fix-non-target",
                        repo=repo,
                        runner=infer_runner(repo),
                        paths=(),
                        mode="review_pack",
                        source_kind="review_calibrate",
                        source_file=path,
                        source_task_id=tid,
                        source_pr=extract_pr_from_task_id(tid),
                        source_ts=ts,
                        raw_source_text=raw_text,
                        quote_candidates=[str(wr.get("outcome")), tid],
                    )
                )
    return out


def _mine_coding_calibration(data: dict[str, Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    out: list[AuthoringBadcase] = []
    tid = str(data.get("task_id") or path.parent.name)
    repo = infer_repo_from_task_id(tid, str(data.get("repo") or ""))
    runner = infer_runner(repo)

    controls = data.get("controls")
    if isinstance(controls, dict):
        for name, row in controls.items():
            if not isinstance(row, dict):
                continue
            outcome = str(row.get("outcome") or row.get("status") or "")
            reason = str(row.get("reason") or row.get("failure_kind") or "")
            if "whitebox" in outcome.lower() or "whitebox" in reason.lower():
                out.extend(
                    _make_badcase(
                        anchor_id="internal-whitebox-coupling",
                        repo=repo,
                        runner=runner,
                        paths=(),
                        mode="coding_audit",
                        source_kind="coding_calibration",
                        source_file=path,
                        source_task_id=tid,
                        source_pr=extract_pr_from_task_id(tid),
                        source_ts=None,
                        raw_source_text=raw_text,
                        quote_candidates=[reason, outcome, str(name)],
                    )
                )
            elif name.startswith("mutant") and outcome in {"survived", "accepted", "passed"}:
                out.extend(
                    _make_badcase(
                        anchor_id="non-exclusive-feature-or-trap",
                        repo=repo,
                        runner=runner,
                        paths=(),
                        mode="coding_audit",
                        source_kind="coding_calibration",
                        source_file=path,
                        source_task_id=tid,
                        source_pr=extract_pr_from_task_id(tid),
                        source_ts=None,
                        raw_source_text=raw_text,
                        quote_candidates=[str(name), outcome],
                    )
                )

    err_msg = str(data.get("error") or data.get("reason") or "")
    if data.get("status") in {"INFRA_ERROR", "HOLD", "failed"} and len(err_msg) >= 12:
        out.extend(
            _make_badcase(
                anchor_id="pytest-collection-import-or-hook-order",
                repo=repo,
                runner=runner,
                paths=(),
                mode="coding_audit",
                source_kind="coding_calibration",
                source_file=path,
                source_task_id=tid,
                source_pr=extract_pr_from_task_id(tid),
                source_ts=None,
                raw_source_text=raw_text,
                quote_candidates=[err_msg],
            )
        )
    return out


def _mine_sealed_replay(data: dict[str, Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    tid = str(data.get("task_id") or path.stem)
    pr_id = str(data.get("pr_id") or "") or None
    repo = infer_repo_from_task_id(tid, str(data.get("repo") or ""))
    runner = infer_runner(repo)
    outcome = data.get("outcome") if isinstance(data.get("outcome"), dict) else {}
    cls = str(outcome.get("classification") or "")
    spec = data.get("spec") if isinstance(data.get("spec"), dict) else {}
    quotes = [
        str(spec.get("actual") or ""),
        str(spec.get("trigger") or ""),
        str(spec.get("quote") or ""),
        cls,
    ]
    if cls == "reference_regression":
        anchor_id = "tainted-type-a-hidden-regression"
    elif cls == "pre_existing":
        anchor_id = "pre-existing-behavior-attribution"
    elif cls == "invalid_execution":
        anchor_id = _classify_invalid_poc_anchor(runner, raw_text)
    else:
        return []
    return _make_badcase(
        anchor_id=anchor_id,
        repo=repo,
        runner=runner,
        paths=[str(spec.get("source") or "")] if spec.get("source") else (),
        mode="probe_type_a",
        source_kind="synthesize_maintainer",
        source_file=path,
        source_task_id=tid,
        source_pr=pr_id,
        source_ts=None,
        raw_source_text=raw_text,
        quote_candidates=quotes,
        extra={"replay_classification": cls},
    )


def _mine_discovery_record(data: dict[str, Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    tid = str(data.get("task_id") or data.get("discovery_id") or path.parent.name)
    repo = infer_repo_from_task_id(tid, str(data.get("repo") or ""))
    runner = infer_runner(repo)
    pr_num = extract_pr_from_task_id(tid, data.get("pr_number"))
    ts = str(data.get("created_at") or data.get("updated_at") or "") or None
    hint = str(data.get("verification_hint") or "")
    title = str(data.get("pr_title") or "")
    status = str(data.get("status") or "")
    head_status = str(data.get("head_status") or "")

    if status == "agent_rejected" or head_status == "head_env_failed":
        anchor_id = _classify_invalid_poc_anchor(runner, hint or title)
    else:
        anchor_id = "tainted-type-a-hidden-regression"

    return _make_badcase(
        anchor_id=anchor_id,
        repo=repo,
        runner=runner,
        paths=(),
        mode="probe_type_a",
        source_kind="synthesize_maintainer",
        source_file=path,
        source_task_id=tid,
        source_pr=pr_num,
        source_ts=ts,
        raw_source_text=raw_text,
        quote_candidates=[hint, title, str(data.get("discovery_id") or "")],
        extra={"discovery_status": status},
    )


def _mine_high_consensus_challenge_queue(
    data: dict[str, Any], path: Path, raw_text: str
) -> list[AuthoringBadcase]:
    """Mine Stage-1 missed Type-A regressions flagged by >=3 independent blind runs in challenge-queue-v2."""
    out: list[AuthoringBadcase] = []
    for item in data.get("items") or []:
        if not isinstance(item, dict) or int(item.get("challenger_runs") or 0) < 3:
            continue
        tid = str(item.get("task_id") or "")
        pr_id = str(item.get("pr_id") or "") or None
        repo = infer_repo_from_task_id(tid, str(item.get("repo") or ""))
        runner = infer_runner(repo, str(item.get("runner") or ""))
        claims = [c for c in (item.get("blind_claims") or []) if isinstance(c, dict)]
        paths = [str(c.get("file")) for c in claims if c.get("file")]
        quotes = [str(c.get("summary") or "") for c in claims if c.get("summary")]
        out.extend(
            _make_badcase(
                anchor_id="tainted-type-a-hidden-regression",
                repo=repo,
                runner=runner,
                paths=paths,
                mode="probe_type_a",
                source_kind="bench_meta_eval",
                source_file=path,
                source_task_id=tid,
                source_pr=pr_id,
                source_ts=None,
                raw_source_text=raw_text,
                quote_candidates=quotes,
                extra={"challenger_runs": item.get("challenger_runs")},
            )
        )
    return out


def _mine_skeptic_verdicts(items: list[Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    """Mine blind-skeptic and 3-state post-fix false-defect verdicts from Authoring A/B evaluations."""
    out: list[AuthoringBadcase] = []
    for row in items:
        if not isinstance(row, dict) or not row.get("false_defect"):
            continue
        uid = str(row.get("unit_id") or "")
        reason = str(row.get("reason") or "")
        source = str(row.get("source") or "")
        repo = infer_repo_from_task_id(uid)
        runner = infer_runner(repo)
        pr_num = extract_pr_from_task_id(uid)
        mode_parts = uid.split("::")
        mode = mode_parts[2] if len(mode_parts) >= 3 else "b_trap"
        low = f"{source} {reason}".lower()
        if "persists_after_fix" in low or "post_fix" in low:
            anchor_id = "persists-after-fix-non-target"
        elif any(k in low for k in ("private", "monkeypatch", "shell", "unwrap", "internal")):
            anchor_id = "internal-whitebox-coupling"
        else:
            anchor_id = "non-blocking-nit-or-preference"
        out.extend(
            _make_badcase(
                anchor_id=anchor_id,
                repo=repo,
                runner=runner,
                paths=(),
                mode=mode,
                source_kind="blind_skeptic_audit",
                source_file=path,
                source_task_id=uid.split("::")[0],
                source_pr=pr_num,
                source_ts=None,
                raw_source_text=raw_text,
                quote_candidates=[reason, uid],
                extra={"arm": row.get("arm"), "source": source},
            )
        )
    return out


def _mine_followup_chains_report(data: dict[str, Any], path: Path, raw_text: str) -> list[AuthoringBadcase]:
    """Mine verified Tier-S cross-file `PR-1 -> PR-2` upstream regression chains into submodule anchors."""
    out: list[AuthoringBadcase] = []
    for c in data.get("chains") or []:
        if not isinstance(c, dict):
            continue
        q = c.get("quality") if isinstance(c.get("quality"), dict) else {}
        if q.get("tier") != "Tier-S":
            continue
        repo = str(c.get("repo") or "").strip().lower()
        if not repo:
            continue
        runner = infer_runner(repo)
        pr1 = str(c.get("pr1_number") or "").strip()
        pr2 = str(c.get("pr2_number") or "").strip()
        paths = [*(c.get("pr1_src_files") or []), *(c.get("pr2_src_files") or [])]
        pr2_title = str(c.get("pr2_title") or "")
        pr1_title = str(c.get("pr1_title") or "")
        ts = str(c.get("pr2_merged_at") or c.get("pr1_merged_at") or "") or None
        out.extend(
            _make_badcase(
                anchor_id="tainted-type-a-hidden-regression",
                repo=repo,
                runner=runner,
                paths=paths,
                mode="b_trap",
                source_kind="followup_chain_miner",
                source_file=path,
                source_task_id=f"{repo.split('/')[-1]}-chain-{pr1}-{pr2}",
                source_pr=pr1 or None,
                source_ts=ts,
                raw_source_text=raw_text,
                quote_candidates=[pr2_title, pr1_title],
                extra={
                    "related_prs": [p for p in (pr1, pr2) if p],
                    "untouched_caller_fix": bool(q.get("has_untouched_caller_fix")),
                },
            )
        )
    return out


def mine_authoring_badcases_from_file(path: Path) -> list[AuthoringBadcase]:
    """Run programmable TraceDance anchors against a single JSON receipt file."""
    if not path.is_file() or path.suffix.lower() != ".json":
        return []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and "false_defect" in data[0] and "unit_id" in data[0]:
            return _mine_skeptic_verdicts(data, path, raw_text)
        return []
    if not isinstance(data, dict):
        return []

    found: list[AuthoringBadcase] = []
    if isinstance(data.get("results"), list) and (
        "tainted_prs" in data or "mode" in data or "route" in data
    ):
        found.extend(_mine_synthesis_or_probe_report(data, path, raw_text))
    elif "pr_id" in data and "mode" in data and isinstance(data.get("attempts"), list):
        unit_prefix = path.stem.split("__")[0]
        lookup_paths: list[str] = []
        for ap in data.get("audit_passes") or []:
            if isinstance(ap, dict):
                for lk in ap.get("lookups") or []:
                    if isinstance(lk, dict):
                        lookup_paths.extend(str(p) for p in (lk.get("paths") or []) if p)
        wrapped = {
            "task_id": unit_prefix,
            "repo": infer_repo_from_task_id(unit_prefix),
            "mode": data.get("mode"),
            "results": [
                {
                    **data,
                    "pr_id": extract_pr_from_task_id(unit_prefix, data.get("pr_id")) or data.get("pr_id"),
                    "extracted_path": lookup_paths[0] if lookup_paths else data.get("test_filename", ""),
                }
            ],
        }
        found.extend(_mine_synthesis_or_probe_report(wrapped, path, raw_text))
    if isinstance(data.get("chains"), list) and "total_tier_s_60d" in data:
        found.extend(_mine_followup_chains_report(data, path, raw_text))
    if "evidence_gaps" in data or ("checks" in data and "eligible_for_pilot" in data):
        found.extend(_mine_meta_eval_or_gt(data, path, raw_text))
    if isinstance(data.get("tasks"), list) and "counts" in data:
        found.extend(_mine_review_supervision(data, path, raw_text))
    if "rows" in data or "before_dependency_corrections" in data or "verified_pairs" in data:
        found.extend(_mine_poc_isolated_or_review_controls(data, path, raw_text))
    if "controls" in data or path.name in {"failed-calibration.json", "calibration.json"}:
        found.extend(_mine_coding_calibration(data, path, raw_text))
    if data.get("protocol") == "public-regression-v1" and isinstance(data.get("outcome"), dict):
        found.extend(_mine_sealed_replay(data, path, raw_text))
    if "discovery_id" in data and "repo" in data:
        found.extend(_mine_discovery_record(data, path, raw_text))
    if str(data.get("queue_version") or "").startswith("challenge-queue-") and isinstance(data.get("items"), list):
        found.extend(_mine_high_consensus_challenge_queue(data, path, raw_text))
    return found


def discover_receipt_files(inputs: Iterable[Path]) -> list[Path]:
    """Expand files and directories into candidate authoring/calibration JSON files."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    match_patterns = (
        "*probe*.json",
        "*report*.json",
        "*supervision*.json",
        "*arbitration*.json",
        "*controls*.json",
        "*calibration*.json",
        "*verdicts*.json",
        "ab-*__*.json",
        "chains_report.json",
        "*.replay.json",
        "meta-eval.json",
        "ground_truth.json",
        "results.json",
        "triage.json",
        "record.json",
        "queue.json",
    )
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)
        elif p.is_dir():
            for pat in match_patterns:
                for hit in sorted(p.rglob(pat)):
                    if not hit.is_file():
                        continue
                    # Skip solver/exam grade files so solver trajectories never enter authoring KB!
                    if hit.name in {"grade.json", "run_meta.json", "decisions.json"}:
                        continue
                    rp = hit.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        candidates.append(hit)
    return candidates


def mine_authoring_badcases(
    inputs: Iterable[Path],
    *,
    confirm_fn: Callable[[AuthoringBadcase], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    """Execute TraceDance Anchor-and-Confirm across historical authoring failure receipts."""
    files = discover_receipt_files(inputs)
    deduped: dict[str, AuthoringBadcase] = {}
    scanned_files = 0

    for fpath in files:
        scanned_files += 1
        for bc in mine_authoring_badcases_from_file(fpath):
            if bc.badcase_id not in deduped:
                deduped[bc.badcase_id] = bc

    confirmed_list: list[AuthoringBadcase] = []
    rejected_count = 0
    for bc in deduped.values():
        if confirm_fn is not None:
            ok, note = confirm_fn(bc)
            bc.confirmed = bool(ok)
            bc.confirm_note = note or ("llm_confirmed" if ok else "llm_rejected")
        if bc.confirmed:
            confirmed_list.append(bc)
        else:
            rejected_count += 1

    by_tier: dict[str, int] = {t: 0 for t in TIERS}
    by_anchor: dict[str, int] = {}
    by_repo: dict[str, int] = {}
    for bc in confirmed_list:
        by_tier[bc.tier] = by_tier.get(bc.tier, 0) + 1
        by_anchor[bc.anchor_id] = by_anchor.get(bc.anchor_id, 0) + 1
        by_repo[bc.repo] = by_repo.get(bc.repo, 0) + 1

    return {
        "scanned_files": scanned_files,
        "candidate_anchors": len(deduped),
        "confirmed_count": len(confirmed_list),
        "rejected_count": rejected_count,
        "by_tier": by_tier,
        "by_anchor": dict(sorted(by_anchor.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_repo": dict(sorted(by_repo.items(), key=lambda kv: (-kv[1], kv[0]))),
        "badcases": [bc.to_dict() for bc in confirmed_list],
    }
