# StoicEval Live (`stoiceval-live`)

**A self-verifying, live GitHub PR benchmark engine with adversarial multi-agent quality gates.**

[English](README.md) | [简体中文](README.zh-CN.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why StoicEval Live?

Continuously harvesting newly merged GitHub PRs solves **data contamination**, but raw PR scraping introduces a second, equally destructive failure mode: **noisy benchmarks**—underspecified issue descriptions, tests coupled to undeclared private internals, weak test suites vulnerable to reward hacking, and silent judge bugs that poison model leaderboards.

**StoicEval Live** turns live GitHub PR streams into **audited, immutable, contamination-free coding agent tasks** through an automated **4-Gate Adversarial Supervision Pipeline** and a **zero-token closed-loop pitfall memory**—with zero mandatory third-party Python dependencies in the core package.

### How It Compares

| Capability | Static Benchmarks (SWE-bench) | Live Scrapers (SWE-bench-Live / SWE-rebench / SWE-Factory) | **StoicEval Live** |
| :--- | :---: | :---: | :---: |
| Continuous live PR ingestion (overlap cursor + 1k bisection) | No | Yes | **Yes** |
| Pre-authoring zero-token fail2pass calibration | Manual | Yes | **Yes** |
| **Gate 1 — Blind Spec-Probe** (breaks reviewer hindsight bias) | No | No | **Yes** |
| **Gate 2 — Independent Red-Team Verifier** (`weak_verifier` / reward-hack test) | No | No | **Yes** |
| **Gate 3 — Deterministic Anti-Drift & Anti-Leakage Gate** (AST test-dilution check) | No | No | **Yes** |
| **Gate 4 — Anonymized Trial-Disagreement Arbitrator** (`JUDGE_BUG` / `SPEC_AMBIGUITY` triage) | No | No | **Yes** |
| Zero-token closed-loop authoring pitfall memory (BM25 + same-PR guard) | No | No | **Yes** |
| Single-machine continuous daemon + Harbor export | No | Partial | **Yes** |

---

## Architecture

```mermaid
flowchart TB
    GH["GitHub Merged PR Stream"] --> Watch["Watch & Queue<br/>(GraphQL 1k Bisection + SQLite WAL)"]
    Watch --> Select["AST Selector<br/>(Difficulty Floor + Pytest Node Map)"]
    Select --> Pkg["Immutable Task Packager<br/>(base.tar.gz + reference.patch + tests.patch)"]
    Pkg --> PreCal["Zero-Token Pre-Calibration<br/>(baseline=FAIL, gold=PASS)"]

    Mem[("Pitfall Memory<br/>(Bilingual BM25, same-PR guarded)")] -.-> Author
    PreCal --> Author["Task Author + Mutant Synthesis<br/>(Public Contract + Partial-Fix Mutant)"]
    Author --> Drift["Gate 3: Deterministic Guard<br/>(Anti-Leakage + AST Anti-Drift)"]
    Drift --> Cal["Calibration + Gate 2: Red-Team Verifier<br/>(Detects weak_verifier / reward hacking)"]
    Cal --> Probe["Gate 1: Blind Spec-Probe<br/>(Read-only base repo + spec ONLY)"]
    Probe --> Review["Independent Reviewer<br/>(accept / revise / reject)"]
    Review -- "revise spec / rework" --> Author
    Review -- "distill pitfalls" -.-> Mem

    Review -- "accept" --> Freeze["Content-Addressed Frozen Release<br/>(SHA-256 Verified)"]
    Freeze --> Export["Blind Workspace / Harbor Export"]
    Freeze --> Trials["Paired Blind Trials<br/>(Isolated base repo + TASK.md only)"]
    Trials --> Arb["Gate 4: Anonymized Trial Arbitrator<br/>(MODEL_FAILURE / JUDGE_BUG / SPEC_AMBIGUITY)"]
    Arb -- "audit lessons" -.-> Mem
    Arb --> Report["Score-Eligible Report & index.json"]
```

---

## The 4 Adversarial Supervision Gates

1. **Gate 1 — Blind Spec-Probe (`supervision/gates.py:blind_spec_probe`)**
   - A read-only agent inspects **only** `instruction.md` and the unpacked baseline snapshot (`base.tar.gz`)—never `tests.patch` or `reference.patch`.
   - Breaks reviewer hindsight ("god-mode") bias by surfacing missing public signatures, exception types, default values, and canonical output formats before a task is frozen.

2. **Gate 2 — Independent Red-Team Verifier (`supervision/gates.py:redteam_mutant`)**
   - Sees `instruction.md`, symbol-centered baseline excerpts, and `tests.patch`—never `reference.patch`.
   - Actively attempts a `reward_hack`, `hardcode`, or `partial_fix` edit. If the exploit passes the offline verifier, `weak_verifier=True` is raised and the reviewer is hard-blocked from accepting the task until black-box assertions are strengthened.

3. **Gate 3 — Deterministic Anti-Drift & Anti-Leakage Gate (`supervision/gates.py:check_rework_drift`)**
   - Pure deterministic Python/AST checks with zero LLM trust assumptions:
     - Blocks upstream GitHub PR/commit URLs, verbatim long lines from `reference.patch`, and newly introduced private symbols (`_helper_name`).
     - Enforces protected amendment checks (`stoiceval_added_checks`).
     - Counts **meaningful** pytest assertions via AST (rejecting trivial `assert True` / `assert 1 == 1` stubs) so rework rounds cannot dilute test coverage when dropping overfitted upstream tests.

4. **Gate 4 — Anonymized Trial-Disagreement Arbitrator (`supervision/gates.py:arbitrate_trials`)**
   - Triggered automatically when paired solvers disagree (`pass`/`fail`) or all fail on a frozen release.
   - Blinds solver identities into hashed `A`/`B` slots and scrubs temp paths and model names from patches and logs.
   - Classifies root cause under strict invariants:
     - `MODEL_FAILURE` → `score_eligible=True`, `recommended_action="freeze"`
     - `JUDGE_BUG` → `score_eligible=False`, `recommended_action="rework_judge"`
     - `SPEC_AMBIGUITY` → `score_eligible=False`, `recommended_action="rework_spec"`
     - `HARNESS_OR_ENV` → `score_eligible=False`, `recommended_action="infra_retry"`

---

## Quickstart

### 1. Install

Requires **Python 3.11+**. The core package has **zero mandatory third-party dependencies** (pure Python stdlib).

```bash
git clone https://github.com/chilltongx/stoiceval-live.git
cd stoiceval-live
pip install -e ".[dev]"
```

### 2. Run the Offline End-to-End Demo (No API Key Needed)

Experience the entire pipeline—git PR packaging, zero-token pre-calibration, authoring + mutant synthesis, Red-Team check, Blind Spec-Probe triggering a spec revision, immutable freeze, paired blind trials, and anonymized disagreement arbitration—in ~2 seconds locally:

```bash
python examples/demo_offline_pipeline.py
```

### 3. Run Against Live GitHub Repositories

Configure any OpenAI-compatible LLM provider (OpenAI, OpenRouter, DeepSeek, Gemini OpenAI-compat, vLLM, etc.) and GitHub auth (`gh auth login` or `GITHUB_TOKEN`):

```bash
cp .env.example .env
export STOICEVAL_API_KEY="sk-..."
export STOICEVAL_API_BASE="https://api.openai.com/v1"
export STOICEVAL_MODEL="gpt-4.1"
```

Run a single cycle (scan → nominate → author → 4-gate supervise → freeze):

```bash
stoiceval-live cycle \
  --repo pallets/click \
  --state .stoiceval/state \
  --out .stoiceval/out \
  --per-repo 1 \
  --prepare-only
```

Or run paired blind evaluations with any coding agent CLI (`{workspace}` and `{task_file}` are injected per isolated attempt):

```bash
stoiceval-live cycle \
  --repo pallets/click \
  --state .stoiceval/state \
  --out .stoiceval/out \
  --docker \
  --profiles examples/repo-profiles.example.json \
  --solver "agent-a=my-agent-a --cwd {workspace} --prompt-file {task_file}" \
  --solver "agent-b=my-agent-b --cwd {workspace} --prompt-file {task_file}"
```

Continuously follow repositories as a lightweight daemon:

```bash
stoiceval-live follow \
  --repo pallets/click \
  --repo encode/httpx \
  --interval 900 \
  --state .stoiceval/state \
  --out .stoiceval/out
```

Export an approved, checksum-verified release as a clean blind workspace or Harbor task:

```bash
stoiceval-live export-blind .stoiceval/out/index.json click-3021 /tmp/click-3021-blind
stoiceval-live export-harbor .stoiceval/out/tasks/click-3021/<fingerprint>/release /tmp/click-3021-harbor
```

---

## Pluggable Interfaces

- **LLM Backend (`StructuredLLMProvider`)**: Built-in `OpenAICompatibleProvider` (pure `urllib`, supports strict `json_schema` with automatic `json_object` fallback) and `CallableLLMProvider` for custom SDKs/tests.
- **Blind Probe Backend (`WorkspaceProbeProvider`)**: Built-in `ReadOnlyWorkspaceProbe` strictly confines file reads and grep to the unpacked baseline snapshot.
- **Verifier Backend (`VerifierBackend`)**:
  - `LocalPytestVerifier` — fast isolated temp-dir execution with source-glob patch restriction, `required_export`/`required_modules` probes, and JUnit XML zero-skip / zero-error validation.
  - `DockerPytestVerifier` — identical protocol inside `--network=none` containers.
- **Solver Adapter (`SolverAdapter`)**: Wrap any external coding-agent CLI via `CommandSolverAdapter`, or plug in Python agents via `FunctionSolverAdapter`.
- **Repository Profiles**: Built-in profiles for popular Python repositories plus custom JSON loading via `--profiles` (see [examples/repo-profiles.example.json](examples/repo-profiles.example.json)).
- **Bilingual Prompting**: Set `STOICEVAL_LANG=en` (default) or `STOICEVAL_LANG=zh`.

---

## Development & Tests

```bash
ruff check src tests examples
pytest
```

## License

[MIT](LICENSE)
