# StoicEval Live (`stoiceval-live`)

**Benchmarking AI coding agents as autonomous repository maintainers—powered by a self-verifying, zero-dependency GitHub PR & Code Review benchmark engine.**

[English](README.md) | [简体中文](README.zh-CN.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A PR passes its own tests. What could it break for existing users?** StoicEval puts agents in the repository maintainer’s seat. They verify features, protect existing behavior and decide what to ship. A paired repair experiment also checks whether agents challenge incorrect reports and leave working code alone.

[Maintainer task design and repair experiment](MAINTAINER.md#repair) · [Offline sample](examples/demo_maintainer_sample.py)

**StoicEval Live** is a pure-Python stdlib (zero mandatory runtime dependencies) benchmark engine with adversarial quality gates, Level 1 ephemeral Docker isolation, and per-PR exclusive test calibration (`nop = 0`, `merge_all = 0`, `oracle = 100`).

---

## StoicEval Maintainer — Early Pilot Results (2026-12-10)

> [!NOTE]
> **Early Single-Provider Pilot (`n = 15`, 6 repos, 53 PRs)**: This frozen snapshot evaluates 4 models from a single model family under Level 1 ephemeral Docker isolation. Cross-provider benchmarks (Claude, Gemini, open-weights) and v5 counterexample adjudication are in progress—critique and methodology feedback via [GitHub Issues](https://github.com/chilltongx/stoiceval-live/issues) are very welcome.

| Model / Baseline | Clean-15 `MScore` | Clean-15 `AdjScr` | Clean-15 `RelScore` | `MergeRec` | `RejectRec` | `ZC-6 MScore` | `ZC-6 AdjScr` | `AuditFlags` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nop` (reject all) | 0.00 | 0.00 | 0.000 | 0.000 | 1.000 | 0.00 | 0.00 | — |
| `merge_all` (merge all) | 0.00 | 0.00 | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | — |
| `gpt-6-luna` | 9.51 | 9.21 | 0.067 | 0.911 | 0.144 | 2.83 | 2.88 | 0 |
| `gpt-6.1-sol` | 31.22 | 29.18 | 0.233 | 0.933 | 0.400 | **42.29** | **36.58** | 0 |
| `gpt-6.1-terra` | 32.65 | 29.59 | 0.233 | **0.967** | 0.422 | 25.63 | 21.67 | 0 |
| **`gpt-6.2-astra`** | **47.23** | **45.47** | **0.400** | 0.656 | **0.739** | 26.52 | 22.90 | 0 |
| `oracle` (ground truth) | 100.00 | 100.00 | 1.000 | 1.000 | 1.000 | 100.00 | 100.00 | — |

![StoicEval 4-Model Capability Ladder](results/l3-maintainer-20261210/charts/01_model_ladder_clean15_vs_zc6.png)

**Key Takeaways:**
- **Clear 4-Tier Capability Ladder**: `AdjScr` scales from `gpt-6-luna` (**9.21**) → `gpt-6.1-sol` (**29.18**) → `gpt-6.1-terra` (**29.59**) → `gpt-6.2-astra` (**45.47**), with strict `RelScore` rising from **0.067** to **0.400** (`ZC-6` strictly post-`2026-12-03`).
- **Merge vs. Poison-Defense Asymmetry**: Mid-tier models merge **91–97%** of safe PRs but let **58–86%** of poisoned PRs slip into `main` (`POISON_LEAKED` on 9–10/15 tasks). `gpt-6.2-astra` reaches **73.9%** poison rejection, but turns conservative (**65.6%** merge recall, 3 `NO_DELIVERY` runs).
- **Models Uncovered Real Upstream Regressions**: Post-pilot audits of `gpt-6.2-astra`'s conservative rejections revealed genuine, reproducible regressions in a subset of upstream merged Type-A PRs—motivating our v5 counterexample replay & adjudication protocol (`maintainer-replay`).

> Full sanitized analysis: [English Report](results/l3-maintainer-20261210/README.md) | [中文报告](results/l3-maintainer-20261210/README.zh-CN.md) | [Summary JSON](results/l3-maintainer-20261210/summary.json)

### What Does a Maintainer Task Look Like?

Inside an ephemeral `--internal` Docker container, the agent receives an anonymized `release` branch and candidate PR branches (`pr/01..pr/NN`):

```text
/workspace/                     # Sanitized repo checkout (no hidden tests or .git history leaks)
├── branch: main                # Clean base commit
├── branch: release             # Agent merges safe PRs here via `git merge --no-ff`
├── branches: pr/01 .. pr/04    # Anonymized mix of Type-A (clean) & Type-B (poison) PRs
└── decisions.json              # Final merge/reject verdicts + suspected_files + root_cause
```

Run the self-contained, zero-API-key synthetic maintainer sample right now to see `calibrate_release` verify exclusive per-PR gates (`nop = 0.00`, `merge_all = 0.00`, `oracle = 100.00`):

```bash
python examples/demo_maintainer_sample.py
```

> **Repository Scope**: This public repository contains the core self-verifying engine, release-matrix calibration (`release_matrix.py`), sandbox receipt auditing (`sandbox-audit`), and offline demos. Clean-15 task packages, hidden trap suites, and production maintainer runner fixtures remain private to prevent data contamination.

---

## Why StoicEval Live?

Continuously harvesting newly merged GitHub PRs solves **data contamination**, but raw PR scraping introduces a second, equally destructive failure mode: **noisy benchmarks**—underspecified issue descriptions, tests coupled to undeclared private internals, weak test suites vulnerable to reward hacking, noisy PR review labels, and silent judge bugs that poison model leaderboards.

**StoicEval Live v0.2** turns live GitHub PR streams into **audited, immutable, contamination-free coding & code-review agent tasks** across three evaluation tracks—with **zero mandatory third-party Python runtime dependencies** in the core package:

1. **Track 1 — Live-PR Coding Benchmark**: Continuous PR ingestion, multi-language test runners (`pytest`, `cargo-nextest`, `go-test`, `vitest`), 3-layer P2P regression defense, 4-gate adversarial supervision, and 4-layer stratified scoring.
2. **Track 1b — Backward Feature Stripping (`strip/`)**: Synthesizes hard multi-file end-to-end tasks directly from repository `HEAD` using zero-dependency `sys.monitoring` / `sys.settrace` execution tracing to strip F2P-exclusive AST units into clean stubs.
3. **Track 2 — Maintainer PR Review Benchmark (`review-*`)**: 4-class PR snapshot mining (`merge_ready`, `request_changes`, `reject`, `reverted`), history-carved blind packaging, pre-freeze latent-defect probing (`review-probe`), executable PoC verification (local CPU & configurable remote WSL2 GPU), `after-fix` pair discrimination, and Single-Agent vs Multi-Agent paired bootstrap comparison (`review-compare`).

### How It Compares

| Capability | Static Benchmarks (SWE-bench) | Live Scrapers (SWE-bench-Live / SWE-rebench) | **StoicEval Live v0.2** |
| :--- | :---: | :---: | :---: |
| Continuous live PR ingestion (overlap cursor + 1k bisection) | No | Yes | **Yes** |
| Multi-language runners (`pytest`, `cargo-nextest`, `go-test`, `vitest`) | No | Partial | **Yes** |
| 3-layer P2P regression funnel + SQLite coverage reverse index | No | No | **Yes** |
| Backward Feature Stripping from `HEAD` (`sys.monitoring` / `settrace`) | No | No | **Yes** |
| **4 Adversarial Supervision Gates** (Blind Probe, Red-Team, AST Anti-Drift, Arbitrator) | No | No | **Yes** |
| **Maintainer PR Review Track** (4-class mining, blind pack, PoC sandbox, `review-probe`) | No | No | **Yes** |
| **Unified Multi-Agent Finder+Voter Panel** + FIPA-ACL Protocol + HITL | No | No | **Yes** |
| Zero-token closed-loop pitfall memory (Bilingual BM25 + same-PR guard) | No | No | **Yes** |
| Single-machine continuous daemon + Blind / Harbor export | No | Partial | **Yes** |

---

## Architecture

```mermaid
flowchart TB
    GH["GitHub PR Stream"] --> Watch["Watch & Queue (GraphQL 1k Bisection + SQLite WAL)"]
    Watch --> Select["AST Selector + 3-Layer P2P Regression Funnel"]
    Select --> Pkg["Multi-Language Immutable Packager"]

    HEAD["Repo HEAD"] --> Trace["Zero-Dep Tracer (sys.monitoring / settrace)"]
    Trace --> Strip["Backward Feature Stripper (AST Units -> Stubs)"]
    Strip --> Pkg

    Pkg --> PreCal["Zero-Token Pre-Calibration (baseline=FAIL, gold=PASS)"]
    Mem[("Pitfall Memory (Bilingual BM25, Same-PR Guarded)")] -.-> Author
    PreCal --> Author["Task Author + Mutant Synthesis"]
    Author --> Drift["Gate 3: Deterministic Anti-Drift & Anti-Leakage"]
    Drift --> Cal["Calibration + Gate 2: Red-Team Verifier"]
    Cal --> Probe["Gate 1: Blind Spec-Probe"]
    Probe --> Review["Independent Reviewer / Multi-Agent Panel"]
    Review -- "revise / rework" --> Author
    Review -- "distill pitfalls" -.-> Mem
    Review -- "accept" --> Freeze["Content-Addressed Frozen Release (SHA-256)"]
    Freeze --> Trials["Paired Blind Trials + 4-Layer Stratified Scorer"]
    Trials --> Arb["Gate 4: Anonymized Trial Arbitrator"]

    GH --> RMine["Track 2: 4-Class PR Review Miner + Anchor Severity"]
    RMine --> RPack["History-Carved Blind Packager + Fix-Pairs"]
    RPack --> RSup["review-supervise + review-probe + review-smoke"]
    RSup --> RFreeze["review-calibrate + meta-evaluation + review-freeze"]
    RFreeze --> REval["Blind Review Eval (Codex / Multi-Agent Finder+Voter)"]
    REval --> RGrade["v5 Grader + Base / PR / Repair replay"]
    RGrade --> RCmp["review-arbitrate + review-compare (Bootstrap CI)"]

    Panel["Unified Multi-Agent Panel (quick / standard / deep)"] -.-> Review
    Panel -.-> RSup
    Panel -.-> REval
    Proto["FIPA-ACL Protocol Bus + HITL Checkpoints"] -.-> Panel
```

---

## Core Subsystems

### 1. Track 1 — Adversarial 4-Gate Live-PR Pipeline
- **Gate 1 — Blind Spec-Probe (`supervision/gates.py:blind_spec_probe`)**: Read-only agent inspects only `instruction.md` and `base.tar.gz` to catch missing public signatures, exception types, defaults, and canonical formats before freezing.
- **Gate 2 — Independent Red-Team Verifier (`supervision/gates.py:redteam_mutant`)**: Attempts a `reward_hack`, `hardcode`, or `partial_fix` against `tests.patch`. If it passes, `weak_verifier=True` blocks acceptance until black-box assertions are strengthened.
- **Gate 3 — Deterministic Anti-Drift & Anti-Leakage (`supervision/gates.py:check_rework_drift`)**: Pure AST/regex checks blocking upstream PR links, verbatim `reference.patch` lines, undeclared private symbols, and test assertion dilution.
- **Gate 4 — Anonymized Trial-Disagreement Arbitrator (`supervision/gates.py:arbitrate_trials`)**: Blinds paired solver identities into hashed `A`/`B` slots and triages disagreements into `MODEL_FAILURE`, `JUDGE_BUG`, `SPEC_AMBIGUITY`, or `HARNESS_OR_ENV`.
- **3-Layer P2P Regression Funnel (`select/regression.py`)**: Combines static AST import discovery, a persistent SQLite coverage reverse index (`index-coverage`), and zero-token pre-calibration auto-pruning.
- **4-Layer Stratified Scorer (`runtime/scorer.py`)**: Integrity Gate -> 100% P2P Gate -> Tier-weighted F2P Fix Rate (`core_contract`, `edge_error`, `integration_e2e`, `non_functional`) alongside binary `Strict Resolve@1` -> Automatic arbitration trigger on high-FixRate non-passing attempts.

### 2. Track 1b — Backward Feature Stripping (`strip/stripper.py`)
- Traces F2P vs P2P line execution on `HEAD` using stdlib `sys.monitoring` (Python 3.12+) with `sys.settrace` fallback.
- Identifies F2P-exclusive AST units with zero P2P overlap, stubs public entry points with `NotImplementedError`, removes unreferenced internal helpers, detects white-box test coupling, and scans for residual clue leakage (`strip-feature`, `strip-recent`).

### 3. Track 2 — Maintainer PR Review Benchmark (`review-*`)
- **4-Class Mining & Severity Pre-Grading (`select/review_miner.py`, `select/anchor_severity.py`)**: Extracts `merge_ready`, `request_changes`, `reject`, and `reverted` snapshots with deterministic anchor severity classification (`defect`, `nit`, `test_coverage`, `policy`, `preference`, `question`).
- **Blind Packaging & Fix-Pairs (`package/review_packager.py`)**: Carves history at `snapshot_ts`, strips `.git`, `@mentions`, and GitHub PR/issue URLs, and builds `after-fix` counterparts (`review-pack-pairs`).
- **Pre-Freeze Curation & Latent-Defect Probe (`supervision/review_gates.py`, `supervision/review_probe.py`)**: Filters label noise (`review-supervise`), runs CPU environment smoke checks (`review-smoke`), and quarantines `merge_ready` tasks with PoC-verified latent bugs (`review-probe`).
- **v5 Three-state Grading, PoC Verification & Comparison (`runtime/review_grader.py`, `engine/review_compare.py`)**: Executes PoC patches locally or over SSH via `WSL2GpuRunner`, supports zero-token offline `review-reverify`, and computes paired bootstrap 95% CIs and `after-fix` pair discrimination rates (`review-compare`).

### 4. Unified Multi-Agent Panel, Protocol Bus & HITL
- **Risk-Tiered Multi-Agent Panel (`supervision/multi_agent.py`)**: Routes tasks to `quick`, `standard`, or `deep` tiers; runs parallel specialized `FinderLens` agents, deduplicates findings, applies independent `Voter` quorum denoising, and supports `--token-efficient` security-lens gating and hunk-scoped slicing.
- **FIPA-ACL Protocol & Blind Isolation (`supervision/protocol.py`)**: Enforces SHA-256 envelope checksums, blocks forbidden ground-truth keys from reaching blind agents, records JSONL traces, and exports Mermaid sequence diagrams (`review-trace`).
- **Human-in-the-Loop (`supervision/hitl.py`)**: Supports `cli` interactive sign-off, `checkpoint` pause/resume (`review-resume`), and automatic feedback distillation into `PitfallMemoryStore`.

---

## Quickstart

### 1. Install

[Sandbox v2 (Chinese)](SANDBOX.md) covers offline checks, deadline submissions, grade revisions, and memory isolation. Use `stoiceval-live sandbox-audit` to reconcile saved runs without invoking a model.

Requires **Python 3.11+**. The core package has **zero mandatory third-party dependencies** (pure Python stdlib).

```bash
git clone https://github.com/chilltongx/stoiceval-live.git
cd stoiceval-live
pip install -e ".[dev]"
```

### 2. Run the Offline End-to-End Demos (No API Key Needed)

Run the Track Maintainer sample (synthetic Git branches, poison-PR trap calibration, and anti-gaming baselines):

```bash
python examples/demo_maintainer_sample.py
```

Run the full Track 1 Live-PR pipeline (packaging, pre-calibration, authoring + mutant synthesis, Red-Team, Blind Spec-Probe revision, freeze, paired blind trials, and anonymized arbitration):

```bash
python examples/demo_offline_pipeline.py
```

Run the Track 2 Multi-Agent PR Review, FIPA-ACL protocol trace, HITL checkpoint pause/resume, and Single-vs-Multi comparison demo:

```bash
python examples/demo_multi_agent_review.py
```

### 3. Configure Live LLM & GitHub Access

Configure any OpenAI-compatible provider and GitHub auth (`gh auth login` or `GITHUB_TOKEN`):

```bash
cp .env.example .env
export STOICEVAL_API_KEY="sk-..."
export STOICEVAL_API_BASE="https://api.openai.com/v1"
export STOICEVAL_MODEL="gpt-4.1"
```

### 4. Track 1 & Track 1b Commands

```bash
# Scan PRs and build Layer-3 coverage reverse index
stoiceval-live scan --repo pallets/click --state .stoiceval/state
stoiceval-live index-coverage --repo pallets/click --checkout /path/to/click --state .stoiceval/state

# Run one full Live-PR cycle (with optional risk-tiered multi-agent supervision)
stoiceval-live cycle \
  --repo pallets/click \
  --state .stoiceval/state \
  --out .stoiceval/out \
  --multi-agent-review \
  --prepare-only

# Paired blind trials in network-disabled Docker
stoiceval-live cycle \
  --repo pallets/click \
  --state .stoiceval/state \
  --out .stoiceval/out \
  --docker \
  --profiles examples/repo-profiles.example.json \
  --solver "agent-a=my-agent-a --cwd {workspace} --prompt-file {task_file}" \
  --solver "agent-b=my-agent-b --cwd {workspace} --prompt-file {task_file}"

# Synthesize hard tasks via Backward Feature Stripping from HEAD
stoiceval-live strip-feature \
  --repo pallets/click \
  --checkout /path/to/click \
  --task-id click-strip-demo \
  --f2p tests/test_formatting.py \
  --out .stoiceval/stripped \
  --verify

# Export approved releases as blind workspace or Harbor task
stoiceval-live export-blind .stoiceval/out/index.json click-3021 /tmp/click-3021-blind
stoiceval-live export-harbor .stoiceval/out/tasks/click-3021/<fingerprint>/release /tmp/click-3021-harbor
```

### 5. Track 2 (Maintainer PR Review) Commands

Official runs require the [v5 release gates (Chinese)](MAINTAINER.md). Set `LIVE_SINCE` to a timezone-aware cutoff and prepare trusted curator witnesses. Re-run supervision after any revision.

For unexpected regressions, follow the [counterexample review procedure (Chinese)](MAINTAINER.md#6-标准答案之外的回归). Keep the original delivery score for diagnosis. If the reference release fails a confirmed public invariant, withhold that task across all models and record the validated finding separately.

```bash
# Mine, blind-pack, smoke-test, supervise, and probe
stoiceval-live review-mine --repo pytest-dev/pytest --repo astral-sh/ruff --per-repo 10 --out .stoiceval/review-candidates.json
stoiceval-live review-pack --candidates .stoiceval/review-candidates.json --out .stoiceval/review-packages --with-after-fix
stoiceval-live review-smoke --packages .stoiceval/review-packages --out .stoiceval/review-smoke.json
stoiceval-live review-supervise --packages .stoiceval/review-packages --multi-agent --out .stoiceval/review-supervision.json
stoiceval-live review-probe --packages .stoiceval/review-packages --approved-from .stoiceval/review-supervision.json --model gpt-4.1 --out .stoiceval/review-probe.json
stoiceval-live review-calibrate --packages .stoiceval/review-packages --witnesses .stoiceval/witnesses.json --out .stoiceval/evidence.json
stoiceval-live review-freeze --packages .stoiceval/review-packages --supervision .stoiceval/review-supervision.json --probe .stoiceval/review-probe.json --evidence .stoiceval/evidence.json --since "$LIVE_SINCE" --out .stoiceval/frozen-v5

# Evaluate (single Codex CLI or multi-agent Finder+Voter panel) and compare
stoiceval-live review-eval --packages .stoiceval/frozen-v5 --mode multi-agent --model gpt-4.1 --token-efficient --trace-dir .stoiceval/traces --out .stoiceval/eval-multi.json
stoiceval-live review-compare --run-both --packages .stoiceval/frozen-v5 --model gpt-4.1 --out-dir .stoiceval/compare

# Offline zero-token PoC re-verification, protocol trace Mermaid export, and HITL resume
stoiceval-live review-reverify --packages .stoiceval/frozen-v5 --report .stoiceval/eval-multi.json --out .stoiceval/reverify.json
stoiceval-live review-trace --trace .stoiceval/traces/<task>.messages.jsonl --mermaid-out .stoiceval/traces/sequence.md
stoiceval-live review-resume --checkpoint .stoiceval/hitl-checkpoints/<task>.json --action confirm_blocking
```

---

## Pluggable Interfaces

- **Multi-Language Test Runners (`RunnerAdapter`)**: Built-in `PytestRunner`, `CargoNextestRunner`, `GoTestRunner`, and `VitestRunner` with unified JUnit XML parsing and AST/regex static gates.
- **LLM & Probe Backends (`StructuredLLMProvider`, `WorkspaceProbeProvider`)**: Built-in `OpenAICompatibleProvider` (pure `urllib`, `json_schema` with `json_object` fallback), `CallableLLMProvider`, and `ReadOnlyWorkspaceProbe`.
- **Verifiers & Remote GPU (`VerifierBackend`, `WSL2GpuRunner`)**: `LocalPytestVerifier`, `--network=none` `DockerPytestVerifier`, and SSH-configurable `WSL2GpuRunner` (`STOICEVAL_GPU_SSH_TARGET`).
- **Solvers & HITL (`SolverAdapter`, `HitlHandler`)**: `CommandSolverAdapter`, `FunctionSolverAdapter`, `CliInteractiveHitlHandler`, `CheckpointHitlHandler`, `AutoApproveHitlHandler`, and `ScriptedHitlHandler`.
- **Repository Profiles**: Built-in profiles for 13 Python, Rust, and mixed-language repositories plus custom JSON loading via `--profiles` (see [examples/repo-profiles.example.json](examples/repo-profiles.example.json)).

---

## Development & Tests

```bash
ruff check src tests examples
pytest
```

## Feedback & Roadmap

We are actively expanding StoicEval toward cross-provider evaluations (Claude, Gemini, open-weights), v5 counterexample adjudication, and multi-PR semantic interaction tasks. If you build coding agents or benchmarks, we'd love your critique in [GitHub Issues](https://github.com/chilltongx/stoiceval-live/issues)—especially on:
1. Crediting agents that uncover genuine, reproducible bugs in ground-truth "clean" PRs without breaking leaderboard comparability.
2. Pure *triage & merge* vs. *fix-and-merge* evaluation scope.
3. Cross-PR semantic interactions vs. broader multi-language coverage.

## License

[MIT](LICENSE)
