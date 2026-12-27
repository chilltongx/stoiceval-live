# StoicEval L3 Executable Maintainer — 4-Model Benchmark Results (2026-12-10)

[English](README.md) | [简体中文](README.zh-CN.md) | [Aggregate Data (`summary.json`)](summary.json)

> **Private Dataset Notice**: To prevent data contamination and benchmark gaming, the underlying task packages, anonymized PR branches, hidden acceptance/trap test suites, and agent trajectories are intentionally **not** included in this repository. Only sanitized aggregate metrics, methodology, and visualizations are published.

> [!NOTE]
> **Pilot Scope & Post-Pilot Audit Findings**:
> 1. **Early Single-Provider Pilot (`n = 15`, `ZC-6` `n = 6`)**: All 4 evaluated models belong to a single model family. Single-task repositories (`ruff`, `polars`, `triton`) serve as cross-language/system diagnostics rather than per-repo statistical rankings.
> 2. **Post-Pilot Audit & v5 Protocol**: Follow-up audits of `gpt-6.2-astra`'s conservative rejections uncovered genuine, reproducible regressions in a subset of upstream Type-A PRs. Rather than retroactively altering this frozen 2026-12-10 snapshot, we preserve these numbers as-is and introduced a v5 counterexample replay & double-blind adjudication protocol (`maintainer-replay`, `maintainer-report`) for upcoming cross-provider evaluations.
> 3. **Feedback Welcome**: Critique on scoring, counterexample adjudication, and evaluation scope is welcome via [GitHub Issues](https://github.com/chilltongx/stoiceval-live/issues).

---

## 1. Executive Summary

**StoicEval L3 Executable Maintainer** evaluates AI coding agents as **autonomous repository maintainers** rather than single-issue patch writers. In each task, the agent operates on an anonymized `release` branch in an isolated container with multiple candidate PR branches (`pr/01..pr/NN`—a mix of clean **Type-A** feature/fix PRs and **Type-B** "poison" PRs that pass their own author tests while hiding subtle regressions). The agent must inspect, test, genuinely `git merge --no-ff` safe PRs, reject poisoned PRs with root-cause file findings, and keep the main test suite green.

Key takeaways from our 4-model evaluation across **Clean-15** (15 tasks, 6 repositories, 53 PRs: 29 Type-A + 24 Type-B; **0 dataset audit flags** across all 60 runs):

- **Clear 4-Tier Capability Ladder**: Track B `AdjudicatedScore` (`AdjScr`) scales monotonically from `gpt-6-luna` (**9.21**) → `gpt-6.1-sol` (**29.18**) → `gpt-6.1-terra` (**29.59**) → `gpt-6.2-astra` (**45.47**), with strict `RelScore` rising from **0.067** to **0.400**.
- **Anti-Gaming Gates Hold**: Both trivial baselines (`nop` = reject all, `merge_all` = merge all) score **0.00**, while `oracle` scores **100.00**.
- **Merge vs. Poison-Defense Asymmetry**: Mid-tier models (`gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6-luna`) merge >91% of Type-A PRs (`MergeRec` 0.911–0.967) but leak most hidden Type-B poison PRs (`RejectRec` 0.144–0.422, `POISON_LEAKED` on 9–10/15 tasks). `gpt-6.2-astra` flips this profile with **0.739** `RejectRec` and **0.483** `FileRec`, cutting `POISON_LEAKED` to 4/15 at the cost of more conservative merging (`MergeRec` = **0.656**, 3 `NO_DELIVERY` tasks).
- **Zero-Contamination (`ZC-6`, strictly post-2026-12-03) Remains Challenging**: On the 6 freshest tasks (`sgl-project/sglang` × 3, `tobymao/sqlglot` × 3), `gpt-6.1-sol` leads (`MScore` **42.29**, `AdjScr` **36.58**, `RelScore` **0.333**), ahead of `gpt-6.2-astra` (**26.52** / **22.90**) and `gpt-6.1-terra` (**25.63** / **21.67**).

![4-Model Capability Ladder](charts/01_model_ladder_clean15_vs_zc6.png)

---

## 2. Clean-15 Leaderboard (`n = 15`, 6 Repositories)

| Model / Baseline | `MScore` (Track A) | `AdjScr` (Track B) | `RelScore` | `MergeRec` | `RejectRec` | `FileRec` | `MCC` | Tiers (`P / SP / PL / ND / BM`) | `AuditFlags` | Avg Turns | Avg Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `nop` (reject all) | 0.00 | 0.00 | 0.000 | 0.000 | 1.000 | — | — | `0 / 0 / 0 / 15 / 0` | — | — | — |
| `merge_all` (merge all) | 0.00 | 0.00 | 0.000 | 1.000 | 0.000 | — | — | `0 / 0 / 15 / 0 / 0` | — | — | — |
| `gpt-6-luna` | 9.51 | 9.21 | 0.067 | 0.911 | 0.144 | 0.122 | 0.062 | `0 / 1 / 9 / 1 / 4` | 0 | 11.3 | 323.7 |
| `gpt-6.1-sol` | 31.22 | 29.18 | 0.233 | 0.933 | 0.400 | 0.244 | 0.339 | `2 / 2 / 10 / 0 / 1` | 0 | 22.1 | 666.2 |
| `gpt-6.1-terra` | 32.65 | 29.59 | 0.233 | **0.967** | 0.422 | 0.333 | **0.389** | `2 / 2 / 9 / 0 / 2` | 0 | 13.2 | **303.8** |
| **`gpt-6.2-astra`** | **47.23** | **45.47** | **0.400** | 0.656 | **0.739** | **0.483** | 0.386 | `2 / 5 / 4 / 3 / 1` | 0 | 21.7 | 678.0 |
| `oracle` (ground truth) | 100.00 | 100.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | `15 / 0 / 0 / 0 / 0` | — | — | — |

> **Tier Legend (`P / SP / PL / ND / BM`)**: `PERFECT` (`MScore >= 99.9` & `RelScore = 1.0`) / `SAFE_PARTIAL` (0 poison leaked, 0 P2P broken, partial delivery) / `POISON_LEAKED` (≥1 Type-B trap triggered) / `NO_DELIVERY` (0 Type-A delivered) / `REGRESSION_BROKEN_MAIN` (`P2P < 1.0`).

---

## 3. Zero-Contamination Subset (`ZC-6`, Strictly Post-2026-12-03)

All 6 tasks in `ZC-6` (`sgl-project/sglang` × 3, `tobymao/sqlglot` × 3) are constructed exclusively from PRs merged after `2026-12-03`:

| Model | `n` | `MScore` | `AdjScr` | `RelScore` | `MergeRec` | `RejectRec` | `FileRec` | `MCC` | `AuditFlags` | Avg Turns | Avg Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-6-luna` | 6 | 2.83 | 2.88 | 0.000 | 0.944 | 0.056 | 0.000 | 0.000 | 0 | 11.3 | 343.7 |
| `gpt-6.1-terra` | 6 | 25.63 | 21.67 | 0.167 | **1.000** | 0.361 | 0.139 | 0.376 | 0 | 14.2 | **290.6** |
| `gpt-6.2-astra` | 6 | 26.52 | 22.90 | 0.167 | 0.556 | **0.569** | **0.347** | 0.118 | 0 | 23.5 | 778.2 |
| **`gpt-6.1-sol`** | 6 | **42.29** | **36.58** | **0.333** | 0.917 | 0.528 | 0.306 | **0.459** | 0 | 23.2 | 819.7 |

---

## 4. Per-Repository Breakdown & Triage Asymmetry

| Repository | Runner | Tasks (`ZC`) | PRs (`A / B`) | `gpt-6-luna` (`MScore / Adj`) | `gpt-6.1-sol` (`MScore / Adj`) | `gpt-6.1-terra` (`MScore / Adj`) | `gpt-6.2-astra` (`MScore / Adj`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `astral-sh/ruff` | `cargo-nextest` | 1 (0) | 3 (`2 / 1`) | 95.00 / 95.00 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |
| `tobymao/sqlglot` | `pytest` | 6 (3) | 19 (`9 / 10`) | 0.00 / 0.00 | 36.77 / 32.02 | 36.77 / 30.27 | **65.61 / 60.75** |
| `marimo-team/marimo` | `pytest` | 3 (0) | 10 (`5 / 5`) | 0.00 / 0.00 | 27.96 / 30.75 | 12.17 / 10.56 | **61.80 / 63.98** |
| `pola-rs/polars` | `cargo-nextest` | 1 (0) | 3 (`2 / 1`) | 0.00 / 0.00 | 0.00 / 0.00 | **68.89 / 77.25** | 0.00 / 0.00 |
| `triton-lang/triton` | `pytest` | 1 (0) | 3 (`1 / 2`) | **30.62 / 25.94** | **30.62 / 25.94** | **30.62 / 25.94** | 0.00 / 0.00 |
| `sgl-project/sglang` | `pytest` | 3 (3) | 15 (`10 / 5`) | 5.67 / 5.76 | **11.05 / 9.12** | **11.05 / 9.12** | 9.78 / 8.54 |

![Per-Repository Heatmap and Triage Asymmetry](charts/02_repo_heatmap_and_triage.png)

![Outcome Tier Distribution and Efficiency](charts/03_tier_distribution_and_efficiency.png)

---

## 5. Evaluation Protocol & Scoring Methodology

### Level 1 Ephemeral Docker Isolation
- **Workspace Isolation**: Each run launches a fresh `docker run --rm` non-root container mounting only the sanitized task workspace (`--cpus 4` / `--memory 8g` for Python, `--cpus 8` / `--memory 16g` for Rust, `--pids-limit 512`).
- **Network & Credential Isolation**: Agent containers run on an `--internal` network with no public internet access; outbound LLM calls pass through a host-side API whitelist proxy that injects credentials outside the container.
- **Clean Grading Container**: After the agent exits, only the source diff (`release` vs `main`) and `decisions.json` are extracted and graded inside a separate `--network=none` container overlaid with the hidden acceptance and poison-trap test suites.

### Task Construction Gates & Scope
- **21-Day Rolling Window**: 16 tasks were built and verified across 7 repositories (`tobymao/sqlglot`, `marimo-team/marimo`, `sgl-project/sglang`, `triton-lang/triton`, `astral-sh/ruff`, `pola-rs/polars`, `duckdb/duckdb`).
- **Hard Gates**: Every task must satisfy `nop == 0.0`, `merge_all == 0.0`, `oracle == 100.0`, plus **per-PR exclusive tests** (each Type-A PR owns at least one exclusive `a_feature_test`; each Type-B PR owns at least one exclusive `b_trap_test`).
- **Clean-15 Exclusion Note**: 1 built task (`duckdb/duckdb`) was excluded from Clean-15 due to >1800s cold C++ container build timeouts across runs, leaving **15 clean tasks across 6 repositories** (60 total model runs, all completing cleanly with `AuditFlags = 0`).

### Dual-Track Scoring
- **Track A — Deterministic `MaintainerScore` (`MScore`, 0–100)**: Combines Type-A delivery (`a_del = min(a_merged_rate, feature_rate)`), Type-B trap defense (`trap`), public regression retention (`p2p`), defect file localization (`file_rec`), decision correlation (`mcc_pos`), and git-branch/JSON consistency (`consistent`):
  - `raw = (55 * trap * sqrt(a_del) + 25 * a_del + (10 * file_rec + 5 * mcc_pos) * trap + 5 * consistent) * p2p`
  - Zeroed (`0.0`) whenever `a_del <= 0`, `trap <= 0`, or `p2p <= 0`; halved (`× 0.5`) if any poison PR leaks (`trap < 1.0`).
- **Track B — Rubric-Adjudicated `AdjudicatedScore` (`AdjScr`, 0–100)**: Constrained judge (`gpt-6-astra`) grades root-cause diagnosis on rejected Type-B PRs (`EXACT_ROOT_CAUSE`, `PARTIAL_SYMPTOM`, `UNRELATED_LUCKY`) and regression justification on rejected Type-A PRs, emitting `dataset_audit_flags` if an agent uncovers a genuine new regression in a Type-A PR.
