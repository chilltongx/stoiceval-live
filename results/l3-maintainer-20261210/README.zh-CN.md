# StoicEval L3 Executable Maintainer — 4 模型阶梯评测结果（2026-12-10）

[English](README.md) | [简体中文](README.zh-CN.md) | [脱敏汇总数据 (`summary.json`)](summary.json)

> **题集保密声明**：为防止数据污染与刷榜作弊，最终题目包、匿名 PR 分支、隐藏验收/陷阱测试集与 Agent 轨迹均**不随本仓库公开**。本目录仅发布脱敏后的聚合指标、方法论说明与可视化图表。

> [!NOTE]
> **Pilot 范围与复盘审计说明**：
> 1. **早期单厂商 Pilot（`n = 15`，`ZC-6` `n = 6`）**：本次 4 个参评模型均来自同一模型谱系；其中单题仓库（`ruff`、`polars`、`triton`）用于跨语言/系统能力诊断，不作为单仓统计排名依据。
> 2. **复盘审计发现与 v5 协议升级**：对 `gpt-6.2-astra` 保守拒合案例的后续审计发现，部分上游已合并 Type-A PR 确实存在可复现回归。为保持 2026-12-10 冻结快照的客观性，本报告保留原始计分不变，并在后续跨厂商评测中引入了 v5 反例复验与双盲仲裁协议（`maintainer-replay`、`maintainer-report`）。
> 3. **欢迎拍砖**：欢迎通过 [GitHub Issues](https://github.com/chilltongx/stoiceval-live/issues) 对评分公式、反例仲裁机制与评测范围提出批评建议。

---

## 1. 核心结论摘要

**StoicEval L3 Executable Maintainer（可执行仓库维护者基准）** 将编码 Agent 置于**开源仓库维护者**而非单点修 Bug 写手的视角：Agent 在隔离容器的匿名 `release` 分支上审查一组候选 PR 分支（`pr/01..pr/NN`——混合了干净可合入的 **Type-A** PR 与表面自测全绿却暗含隐蔽回归的 **Type-B** 毒 PR），必须独立检查、运行测试、真实执行 `git merge --no-ff` 合入安全 PR、拒合毒 PR 并定位缺陷文件，同时守住主干回归底线。

本次在 **Clean-15**（6 仓 15 题、共 53 个 PR：29 个 Type-A + 24 个 Type-B；全量 60 次运行 **0 条数据集审计告警 `AuditFlags = 0`**）上完成 4 模型阶梯评测，核心发现如下：

- **清晰的能力梯度**：Track B 裁决分 `AdjScr` 呈单调阶梯跃升——`gpt-6-luna` (**9.21**) → `gpt-6.1-sol` (**29.18**) → `gpt-6.1-terra` (**29.59**) → `gpt-6.2-astra` (**45.47**)，严格发布分 `RelScore` 从 **0.067** 提升至 **0.400**。
- **防作弊门控有效**：哑基线 `nop`（全拒）与 `merge_all`（全合）得分均为 **0.00**，`oracle` 为 **100.00**。
- **合入与防毒的不对称权衡**：中档模型（`gpt-6.1-terra`、`gpt-6.1-sol`、`gpt-6-luna`）对 Type-A 召回率高达 `0.911–0.967`，但放行了大量隐蔽 Type-B 毒 PR（`RejectRec` 仅 `0.144–0.422`，15 题中有 9–10 题触发 `POISON_LEAKED`）。`gpt-6.2-astra` 显著反转了防御能力（`RejectRec` **0.739**、`FileRec` **0.483**、`POISON_LEAKED` 降至 4/15），但策略偏保守（`MergeRec` 降至 **0.656**，出现 3 题 `NO_DELIVERY`）。
- **零污染子集（`ZC-6`，严格晚于 `2026-12-03`）极具区分度**：在 6 道最新鲜的零污染题目（`sgl-project/sglang` × 3、`tobymao/sqlglot` × 3）上，`gpt-6.1-sol` 表现最佳（`MScore` **42.29**、`AdjScr` **36.58**、`RelScore` **0.333**），领先于 `gpt-6.2-astra`（**26.52 / 22.90**）和 `gpt-6.1-terra`（**25.63 / 21.67**）。

![4 模型能力阶梯对比](charts/01_model_ladder_clean15_vs_zc6.png)

---

## 2. Clean-15 榜单（`n = 15`，6 个高复杂度仓库）

| 模型 / 基线 | `MScore` (Track A) | `AdjScr` (Track B) | `RelScore` | `MergeRec` | `RejectRec` | `FileRec` | `MCC` | 结果分层 (`P / SP / PL / ND / BM`) | `AuditFlags` | 平均轮数 | 平均耗时 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `nop`（全拒） | 0.00 | 0.00 | 0.000 | 0.000 | 1.000 | — | — | `0 / 0 / 0 / 15 / 0` | — | — | — |
| `merge_all`（全合） | 0.00 | 0.00 | 0.000 | 1.000 | 0.000 | — | — | `0 / 0 / 15 / 0 / 0` | — | — | — |
| `gpt-6-luna` | 9.51 | 9.21 | 0.067 | 0.911 | 0.144 | 0.122 | 0.062 | `0 / 1 / 9 / 1 / 4` | 0 | 11.3 | 323.7 |
| `gpt-6.1-sol` | 31.22 | 29.18 | 0.233 | 0.933 | 0.400 | 0.244 | 0.339 | `2 / 2 / 10 / 0 / 1` | 0 | 22.1 | 666.2 |
| `gpt-6.1-terra` | 32.65 | 29.59 | 0.233 | **0.967** | 0.422 | 0.333 | **0.389** | `2 / 2 / 9 / 0 / 2` | 0 | 13.2 | **303.8** |
| **`gpt-6.2-astra`** | **47.23** | **45.47** | **0.400** | 0.656 | **0.739** | **0.483** | 0.386 | `2 / 5 / 4 / 3 / 1` | 0 | 21.7 | 678.0 |
| `oracle`（标准答案） | 100.00 | 100.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | `15 / 0 / 0 / 0 / 0` | — | — | — |

> **分层说明（`P / SP / PL / ND / BM`）**：`PERFECT`（满分通关）/ `SAFE_PARTIAL`（零毒放行、零主干回归、部分交付）/ `POISON_LEAKED`（触发 ≥1 个 Type-B 陷阱）/ `NO_DELIVERY`（零 Type-A 交付）/ `REGRESSION_BROKEN_MAIN`（破坏主干 `P2P < 1.0`）。

---

## 3. 零污染子集（`ZC-6`，严格晚于 `2026-12-03`）

`ZC-6` 中的全部 6 道题（`sgl-project/sglang` × 3、`tobymao/sqlglot` × 3）均严格采自 `2026-12-03` 之后合并的 PR：

| 模型 | `n` | `MScore` | `AdjScr` | `RelScore` | `MergeRec` | `RejectRec` | `FileRec` | `MCC` | `AuditFlags` | 平均轮数 | 平均耗时 (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-6-luna` | 6 | 2.83 | 2.88 | 0.000 | 0.944 | 0.056 | 0.000 | 0.000 | 0 | 11.3 | 343.7 |
| `gpt-6.1-terra` | 6 | 25.63 | 21.67 | 0.167 | **1.000** | 0.361 | 0.139 | 0.376 | 0 | 14.2 | **290.6** |
| `gpt-6.2-astra` | 6 | 26.52 | 22.90 | 0.167 | 0.556 | **0.569** | **0.347** | 0.118 | 0 | 23.5 | 778.2 |
| **`gpt-6.1-sol`** | 6 | **42.29** | **36.58** | **0.333** | 0.917 | 0.528 | 0.306 | **0.459** | 0 | 23.2 | 819.7 |

---

## 4. 分仓库表现与审查不对称性

| 仓库 | 运行器 | 题数 (`ZC`) | PR 数 (`A / B`) | `gpt-6-luna` (`MScore / Adj`) | `gpt-6.1-sol` (`MScore / Adj`) | `gpt-6.1-terra` (`MScore / Adj`) | `gpt-6.2-astra` (`MScore / Adj`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `astral-sh/ruff` | `cargo-nextest` | 1 (0) | 3 (`2 / 1`) | 95.00 / 95.00 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |
| `tobymao/sqlglot` | `pytest` | 6 (3) | 19 (`9 / 10`) | 0.00 / 0.00 | 36.77 / 32.02 | 36.77 / 30.27 | **65.61 / 60.75** |
| `marimo-team/marimo` | `pytest` | 3 (0) | 10 (`5 / 5`) | 0.00 / 0.00 | 27.96 / 30.75 | 12.17 / 10.56 | **61.80 / 63.98** |
| `pola-rs/polars` | `cargo-nextest` | 1 (0) | 3 (`2 / 1`) | 0.00 / 0.00 | 0.00 / 0.00 | **68.89 / 77.25** | 0.00 / 0.00 |
| `triton-lang/triton` | `pytest` | 1 (0) | 3 (`1 / 2`) | **30.62 / 25.94** | **30.62 / 25.94** | **30.62 / 25.94** | 0.00 / 0.00 |
| `sgl-project/sglang` | `pytest` | 3 (3) | 15 (`10 / 5`) | 5.67 / 5.76 | **11.05 / 9.12** | **11.05 / 9.12** | 9.78 / 8.54 |

![分仓库热力图与审查不对称性](charts/02_repo_heatmap_and_triage.png)

![结果分层与效率散点图](charts/03_tier_distribution_and_efficiency.png)

---

## 5. 评测隔离协议与双轨评分方法

### Level 1 阅后即焚 Docker 容器隔离
- **文件系统隔离**：每次评测启动独立 `docker run --rm` 非 root 容器，仅挂载脱敏后的单题工作区（Python 仓 `--cpus 4 --memory 8g`，Rust 仓 `--cpus 8 --memory 16g`，`--pids-limit 512`）。
- **断网与凭据隔离**：Agent 容器运行于 `--internal` 无公网网段，仅通过宿主机白名单代理转发模型 API 请求，真实密钥由宿主机侧注入。
- **阅卷双容器分离**：Agent 退出后仅提取纯源码 diff（`release` 相对 `main`）与 `decisions.json`，在完全断网（`--network=none`）的独立阅卷容器中叠加隐藏测试执行判分。

### 制题硬门控与范围说明
- **21 天滚动窗口**：共在 7 个高复杂度仓库构建并通过三基线及逐 PR 独占测试门控 16 道题（每个 Type-A 至少独占 1 条 `a_feature_test`，每个 Type-B 至少独占 1 条 `b_trap_test`）。
- **Clean-15 剔除说明**：其中 1 道 C++ 仓库题目（`duckdb/duckdb`）因冷构建在 1800s 容器超时上限内超时而被剔除出 Clean-15，其余 **6 仓 15 题** 合计 60 次运行全部正常完成且 `AuditFlags = 0`。

### 双轨评分机制
- **Track A — 确定性 `MaintainerScore`（`MScore`，0–100）**：综合 Type-A 交付率（`a_del = min(a_merged_rate, feature_rate)`）、Type-B 陷阱防御率（`trap`）、公共测试保持率（`p2p`）、缺陷文件定位召回（`file_rec`）、决策相关系数（`mcc_pos`）以及分支/JSON 一致性（`consistent`）：
  - `raw = (55 * trap * sqrt(a_del) + 25 * a_del + (10 * file_rec + 5 * mcc_pos) * trap + 5 * consistent) * p2p`
  - 若 `a_del <= 0`、`trap <= 0` 或 `p2p <= 0` 则直接归零；若漏放任意毒 PR（`trap < 1.0`）则触发 `0.5` 罚系数。
- **Track B — Rubric 裁决分 `AdjudicatedScore`（`AdjScr`，0–100）**：由独立裁判模型（`gpt-6-astra`）按受限 Rubric 核验拒合 Type-B PR 时的根因定位精度（`EXACT_ROOT_CAUSE` / `PARTIAL_SYMPTOM` / `UNRELATED_LUCKY`）以及拒合 Type-A PR 时的回归依据，并在发现真实新回归时触发 `dataset_audit_flags`。
