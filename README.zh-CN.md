# StoicEval Live (`stoiceval-live`)

**带对抗式多 Agent 质检门控的多轨实时 GitHub PR 与 Code Review 自验证评测引擎**

[English](README.md) | [简体中文](README.zh-CN.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 为什么做 StoicEval Live？

从 GitHub 持续拉取新合并 PR 可以解决静态题集的**数据污染**问题，但如果只做原始 PR 抓取 + fail2pass，很快会遇到第二类更致命的问题：**脏题污染榜单**——Issue 描述语焉不详、隐藏测试强绑未声明的私有实现、测试过弱可被硬编码/投机补丁骗过、PR 审稿标签含噪、以及盲测分歧中的裁判误判。

**StoicEval Live v0.2** 在纯 Python 标准库（核心包零强制第三方运行依赖）之上，构建了一套覆盖**三条评测赛道 + 统一多 Agent 审校面板 + 零 Token 避坑记忆闭环**的完整引擎：

1. **Track 1 — Live-PR 编码求解评测**：持续重叠游标扫描、多语言运行器（`pytest` / `cargo-nextest` / `go-test` / `vitest`）、3 层 P2P 回归漏斗、四重对抗式质检门控、以及 4 层分层计分器。
2. **Track 1b — 反向特征剥离（`strip/`）**：直接从仓库 `HEAD` 出发，利用零依赖 `sys.monitoring` / `sys.settrace` 动态追踪 F2P 独占 AST 单元并剥离为 stub，合成长程多文件难题。
3. **Track 2 — Maintainer PR Review 审稿评测（`review-*`）**：4 类历史快照挖掘（`merge_ready` / `request_changes` / `reject` / `reverted`）、历史切割盲审打包、冻结前潜在缺陷探针（`review-probe`）、可执行 PoC 沙箱复验（本地 CPU 与可配置远程 WSL2 GPU）、`after-fix` 修复前后配对测试，以及单 Agent vs 多 Agent 配对 Bootstrap 对比（`review-compare`）。

### 核心能力对比

| 能力 | 静态题集（SWE-bench） | 常规实时抓取（SWE-bench-Live / SWE-rebench） | **StoicEval Live v0.2** |
| :--- | :---: | :---: | :---: |
| 持续重叠游标扫描（含 1,000 条自动二分） | 否 | 是 | **是** |
| 多语言运行器（`pytest` / `cargo-nextest` / `go-test` / `vitest`） | 否 | 部分 | **是** |
| 3 层 P2P 回归漏斗 + SQLite 动态覆盖率倒排索引 | 否 | 否 | **是** |
| 基于 `HEAD` 的反向特征剥离（`sys.monitoring` / `settrace`） | 否 | 否 | **是** |
| **四重对抗式质检门控**（盲测探针 / 红队防作弊 / AST 反稀释 / 匿名仲裁） | 否 | 否 | **是** |
| **PR Review 审稿赛道**（4 类挖掘 / 盲审打包 / PoC 沙箱 / `review-probe`） | 否 | 否 | **是** |
| **统一多 Agent Finder+Voter 面板** + FIPA-ACL 协议总线 + HITL | 否 | 否 | **是** |
| 零 Token 闭环制题避坑记忆（双语 BM25 + 同 PR 隔离防泄漏） | 否 | 否 | **是** |
| 单机常驻守护 + 盲测工作区 / Harbor 导出 | 否 | 部分 | **是** |

---

## 最新评测结果：StoicEval L3 Executable Maintainer（2026-12-10）

在 Level 1 阅后即焚 Docker 容器隔离下，围绕 **Clean-15**（6 仓 15 题：`sqlglot` / `marimo` / `sglang` / `ruff` / `polars` / `triton`，共 53 个 PR，**0 条数据集审计告警**）与严格晚于 `2026-12-03` 的**零污染子集（`ZC-6`）**完成 4 模型阶梯评测：

| 模型 / 基线 | Clean-15 `MScore` | Clean-15 `AdjScr` | Clean-15 `RelScore` | `MergeRec` | `RejectRec` | `ZC-6 MScore` | `ZC-6 AdjScr` | `AuditFlags` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nop`（全拒） | 0.00 | 0.00 | 0.000 | 0.000 | 1.000 | 0.00 | 0.00 | — |
| `merge_all`（全合） | 0.00 | 0.00 | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | — |
| `gpt-6-luna` | 9.51 | 9.21 | 0.067 | 0.911 | 0.144 | 2.83 | 2.88 | 0 |
| `gpt-6.1-sol` | 31.22 | 29.18 | 0.233 | 0.933 | 0.400 | **42.29** | **36.58** | 0 |
| `gpt-6.1-terra` | 32.65 | 29.59 | 0.233 | **0.967** | 0.422 | 25.63 | 21.67 | 0 |
| **`gpt-6.2-astra`** | **47.23** | **45.47** | **0.400** | 0.656 | **0.739** | 26.52 | 22.90 | 0 |
| `oracle`（标准答案） | 100.00 | 100.00 | 1.000 | 1.000 | 1.000 | 100.00 | 100.00 | — |

![StoicEval L3 4 模型能力阶梯对比](results/l3-maintainer-20261210/charts/01_model_ladder_clean15_vs_zc6.png)

> 为防止数据污染与刷榜作弊，最终题目包与隐藏测试集均保持私有不公开。完整分析请见 [中文详细报告](results/l3-maintainer-20261210/README.zh-CN.md)、[English Report](results/l3-maintainer-20261210/README.md) 与 [脱敏汇总数据 (`summary.json`)](results/l3-maintainer-20261210/summary.json)。

---

## 总体架构

```mermaid
flowchart TB
    GH["GitHub PR 流"] --> Watch["Watch & Queue (GraphQL 1k 二分 + SQLite WAL)"]
    Watch --> Select["AST 候选筛选器 + 3层 P2P 回归漏斗"]
    Select --> Pkg["多语言不可变任务打包"]

    HEAD["仓库 HEAD"] --> Trace["零依赖动态追踪 (sys.monitoring / settrace)"]
    Trace --> Strip["反向特征剥离 (AST 独占单元 -> Stub)"]
    Strip --> Pkg

    Pkg --> PreCal["零 Token 预校准 (baseline=FAIL, gold=PASS)"]
    Mem[("制题避坑记忆 (双语 BM25 + 同 PR 隔离)")] -.-> Author
    PreCal --> Author["制题与反例变异体合成"]
    Author --> Drift["门控 3：确定性反漂移与防泄题门禁"]
    Drift --> Cal["离线校准 + 门控 2：独立红队防作弊"]
    Cal --> Probe["门控 1：盲测契约探针"]
    Probe --> Review["独立审核员 / 多 Agent 审校面板"]
    Review -- "修订 / 返工" --> Author
    Review -- "蒸馏避坑经验" -.-> Mem
    Review -- "accept" --> Freeze["内容寻址冻结发布包 (SHA-256)"]
    Freeze --> Trials["配对盲测求解 + 4层分层计分器"]
    Trials --> Arb["门控 4：匿名分歧仲裁器"]

    GH --> RMine["Track 2：4类 PR 审稿挖掘 + 锚点严重度预分级"]
    RMine --> RPack["历史切割盲审打包 + 修复前后配对"]
    RPack --> RSup["review-supervise + review-probe + review-smoke"]
    RSup --> RFreeze["review-calibrate + 反例验收 + review-freeze"]
    RFreeze --> REval["盲审评测 (Codex / 多 Agent Finder+Voter 面板)"]
    REval --> RGrade["v5 评分器 + 基线 / PR / 修复对照复验"]
    RGrade --> RCmp["review-arbitrate + review-compare (Bootstrap 显著性)"]

    Panel["统一多 Agent 面板 (quick / standard / deep)"] -.-> Review
    Panel -.-> RSup
    Panel -.-> REval
    Proto["FIPA-ACL 协议总线 + HITL 断点人工介入"] -.-> Panel
```

---

## 核心子系统

### 1. Track 1 — 四重对抗式门控与分层计分
- **门控 1：Blind Spec-Probe 盲测契约探针（`supervision/gates.py:blind_spec_probe`）**：只读基线源码与公开题面，提前暴露缺失的公开签名、异常类型、默认值与输出格式约定。
- **门控 2：独立 Red-Team 红队防作弊（`supervision/gates.py:redteam_mutant`）**：尝试构造 `reward_hack` / `hardcode` / `partial_fix`，一旦通过测试即触发 `weak_verifier=True` 阻断合入。
- **门控 3：确定性反漂移与防泄题（`supervision/gates.py:check_rework_drift`）**：纯 Python/AST 检查，阻断上游 PR 链接、参考补丁原行泄漏、私有符号暴露与测试断言稀释。
- **门控 4：匿名分歧仲裁器（`supervision/gates.py:arbitrate_trials`）**：将双求解器身份匿名化为 `A`/`B` 槽位，严格四分类归因（`MODEL_FAILURE` / `JUDGE_BUG` / `SPEC_AMBIGUITY` / `HARNESS_OR_ENV`）。
- **3 层 P2P 回归漏斗（`select/regression.py`）**：静态导入分析 + SQLite 动态覆盖率倒排索引（`index-coverage`）+ 预校准自动剪枝。
- **4 层分层计分器（`runtime/scorer.py`）**：Integrity Gate → 100% P2P 门禁 → 分层加权 F2P 修复率（与 `Strict Resolve@1` 并行）→ 高分未通过自动触发仲裁。

### 2. Track 1b — 反向特征剥离（`strip/stripper.py`）
- 使用标准库 `sys.monitoring`（Python 3.12+）与 `sys.settrace` 回退追踪 F2P 与 P2P 行级覆盖，定位 F2P 独占 AST 单元并剥离为 `NotImplementedError` stub，自动检测白盒测试耦合与残余线索泄漏（`strip-feature`、`strip-recent`）。

### 3. Track 2 — Maintainer PR Review 审稿评测（`review-*`）
- **4 类样本挖掘与确定性严重度分级（`select/review_miner.py`, `select/anchor_severity.py`）**：提取 `merge_ready`、`request_changes`、`reject`、`reverted` 快照，预过滤纯排版/覆盖率建议等低价值锚点。
- **历史切割盲审打包与配对（`package/review_packager.py`）**：按 `snapshot_ts` 切割历史，彻底剥离 `.git`、`@mention` 与 GitHub 链接，支持生成 `after-fix` 对照组（`review-pack-pairs`）。
- **题面质检、冒烟与潜在缺陷探针（`supervision/review_gates.py`, `supervision/review_probe.py`）**：`review-supervise` 清洗题面与标签，`review-smoke` 验证环境可用性，`review-probe` 在冻结前隔离隐藏可复现缺陷的 `merge_ready` 样本。
- **v5 三状态评分、PoC 复验与对比报告（`runtime/review_grader.py`, `engine/review_compare.py`）**：支持本地与远程 SSH `WSL2GpuRunner` 验证 PoC、零 Token 离线 `review-reverify`，以及带 Bootstrap 95% CI 的 `review-compare`。

### 4. 统一多 Agent 审校面板、FIPA-ACL 协议与 HITL
- **风险分层多 Agent 面板（`supervision/multi_agent.py`）**：自动按风险分流至 `quick` / `standard` / `deep`，并行多视角 Finder 检出 + 去重 + 独立 Voter 法定人数去噪，支持 `--token-efficient` 安全视角门控与 Hunk 切片。
- **FIPA-ACL 协议总线（`supervision/protocol.py`）**：SHA-256 信封校验、盲测敏感字段硬隔离、JSONL 轨迹留存及 Mermaid 时序图导出（`review-trace`）。
- **HITL 人工介入（`supervision/hitl.py`）**：支持交互式/断点式人工签署与分歧裁决（`review-resume`），并将人工反馈回流至 `PitfallMemoryStore`。

---

## 快速开始

[沙箱 v2](SANDBOX.md) 说明离线预检、截止提交、复判和经验隔离。用 `stoiceval-live sandbox-audit` 离线核对运行回执。

### 1. 安装

需要 **Python 3.11+**，核心包无任何第三方运行依赖：

```bash
git clone https://github.com/chilltongx/stoiceval-live.git
cd stoiceval-live
pip install -e ".[dev]"
```

### 2. 无需 API Key，运行双轨离线全链路 Demo

运行 Track 1 Live-PR 全链路离线 Demo：

```bash
python examples/demo_offline_pipeline.py
```

运行 Track 2 多 Agent 审校、FIPA-ACL 协议轨迹、HITL 断点续审与对比报告 Demo：

```bash
python examples/demo_multi_agent_homework.py
```

### 3. 接入真实 GitHub 仓库与任意模型/Agent

```bash
cp .env.example .env
export STOICEVAL_API_KEY="sk-..."
export STOICEVAL_API_BASE="https://api.openai.com/v1"
export STOICEVAL_MODEL="gpt-4.1"
export STOICEVAL_LANG="zh"
```

### 4. Track 1 & Track 1b 常用命令

```bash
# 扫描 PR 并构建 Layer-3 动态覆盖率索引
stoiceval-live scan --repo pallets/click --state .stoiceval/state
stoiceval-live index-coverage --repo pallets/click --checkout /path/to/click --state .stoiceval/state

# 单轮运行（支持开启风险分层多 Agent 监督）
stoiceval-live cycle \
  --repo pallets/click \
  --state .stoiceval/state \
  --out .stoiceval/out \
  --multi-agent-review \
  --prepare-only

# 从 HEAD 反向剥离合成长程难题
stoiceval-live strip-feature \
  --repo pallets/click \
  --checkout /path/to/click \
  --task-id click-strip-demo \
  --f2p tests/test_formatting.py \
  --out .stoiceval/stripped \
  --verify

# 导出经 SHA-256 校验的纯净盲测工作区或 Harbor 任务包
stoiceval-live export-blind .stoiceval/out/index.json click-3021 /tmp/click-3021-blind
stoiceval-live export-harbor .stoiceval/out/tasks/click-3021/<fingerprint>/release /tmp/click-3021-harbor
```

### 5. Track 2（PR Review 审稿赛道）常用命令

正式评测使用 [V5 制题与验收流程](MAINTAINER.md)。先设置带时区的 `LIVE_SINCE`，准备仅供出题者使用的三状态复现用例。改写过的题面须重新审核，不能自动批准。

发现参考答案之外的回归时，按[反例复验与裁决流程](MAINTAINER.md#6-标准答案之外的回归)核对公开契约和独立测试。原始交付分保留作诊断。若反例推翻参考发布，所有模型的同题成绩一并暂停，已核实的发现单独记录。

```bash
# 挖掘、盲审打包、环境冒烟、质检监督与潜在缺陷探针
stoiceval-live review-mine --repo pytest-dev/pytest --repo astral-sh/ruff --per-repo 10 --out .stoiceval/review-candidates.json
stoiceval-live review-pack --candidates .stoiceval/review-candidates.json --out .stoiceval/review-packages --with-after-fix
stoiceval-live review-smoke --packages .stoiceval/review-packages --out .stoiceval/review-smoke.json
stoiceval-live review-supervise --packages .stoiceval/review-packages --multi-agent --out .stoiceval/review-supervision.json
stoiceval-live review-probe --packages .stoiceval/review-packages --approved-from .stoiceval/review-supervision.json --model gpt-4.1 --out .stoiceval/review-probe.json
stoiceval-live review-calibrate --packages .stoiceval/review-packages --witnesses .stoiceval/witnesses.json --out .stoiceval/evidence.json
stoiceval-live review-freeze --packages .stoiceval/review-packages --supervision .stoiceval/review-supervision.json --probe .stoiceval/review-probe.json --evidence .stoiceval/evidence.json --since "$LIVE_SINCE" --out .stoiceval/frozen-v5

# 运行多 Agent 盲审并生成 Single vs Multi 对比报告
stoiceval-live review-eval --packages .stoiceval/frozen-v5 --mode multi-agent --model gpt-4.1 --token-efficient --trace-dir .stoiceval/traces --out .stoiceval/eval-multi.json
stoiceval-live review-compare --run-both --packages .stoiceval/frozen-v5 --model gpt-4.1 --out-dir .stoiceval/compare

# 离线零 Token PoC 复验、协议 Mermaid 导出与 HITL 断点续审
stoiceval-live review-reverify --packages .stoiceval/frozen-v5 --report .stoiceval/eval-multi.json --out .stoiceval/reverify.json
stoiceval-live review-trace --trace .stoiceval/traces/<task>.messages.jsonl --mermaid-out .stoiceval/traces/sequence.md
stoiceval-live review-resume --checkpoint .stoiceval/hitl-checkpoints/<task>.json --action confirm_blocking
```

#### 可选在线支路：Upstream Discovery Sidecar（`discovery-*`）
与离线主干评测完全解耦，仅从已保存的 `review-eval` / `review-probe` 报告中收集经 PoC 实锤的潜藏回归，联网复核上游最新 `HEAD`、由独立 Reviewer Agent 查重并起草 Issue，默认以 `dry-run` 预览后才可通过 `gh` 推送：

```bash
stoiceval-live discovery-collect --report .stoiceval/eval-v2.json --packages .stoiceval/review-packages --out .stoiceval/upstream-discoveries
stoiceval-live discovery-dedup --store .stoiceval/upstream-discoveries
stoiceval-live discovery-verify-head --store .stoiceval/upstream-discoveries
stoiceval-live discovery-review --store .stoiceval/upstream-discoveries --model gpt-4.1
stoiceval-live discovery-publish --store .stoiceval/upstream-discoveries --discovery-id <id>            # 默认 dry-run 预览
stoiceval-live discovery-publish --store .stoiceval/upstream-discoveries --discovery-id <id> --confirm-publish
```

---

## 本地测试

```bash
ruff check src tests examples
pytest
```

## 许可证

[MIT](LICENSE)
