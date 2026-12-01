# StoicEval Live (`stoiceval-live`)

**带对抗式多 Agent 质检门控的实时 GitHub PR 制题与自验证评测引擎**

[English](README.md) | [简体中文](README.zh-CN.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 为什么做 StoicEval Live？

从 GitHub 持续拉取新合并 PR 可以解决静态题集的**数据污染**问题，但如果只做原始 PR 抓取 + fail2pass，很快会遇到第二类更致命的问题：**脏题污染榜单**——Issue 描述语焉不详、隐藏测试强绑未声明的私有实现、测试过弱可被硬编码/投机补丁骗过、以及盲测分歧中的裁判误判。

**StoicEval Live** 在实时 PR 采集之上，构建了一套完整的**四重对抗式多 Agent 质检门控 + 零 Token 制题避坑记忆闭环**，核心包基于纯 Python 标准库实现（零强制第三方依赖），单机即可 24/7 持续产出不可变、可复验的高质量 Coding Agent 评测任务。

### 核心能力对比

| 能力 | 静态题集（SWE-bench） | 常规实时抓取（SWE-bench-Live / SWE-rebench / SWE-Factory） | **StoicEval Live** |
| :--- | :---: | :---: | :---: |
| 持续重叠游标扫描（含 1,000 条自动二分） | 否 | 是 | **是** |
| 制题前零 Token fail2pass 预校准 | 手工 | 是 | **是** |
| **门控 1：Blind Spec-Probe 盲测契约探针**（打破审题上帝视角） | 否 | 否 | **是** |
| **门控 2：独立 Red-Team 红队防作弊验证**（检出 `weak_verifier`） | 否 | 否 | **是** |
| **门控 3：确定性反漂移与防泄题门禁**（AST 有效断言计数防测试稀释） | 否 | 否 | **是** |
| **门控 4：匿名化试跑分歧仲裁器**（自动分离 `JUDGE_BUG` / `SPEC_AMBIGUITY`） | 否 | 否 | **是** |
| 零 Token 闭环制题避坑记忆（双语 BM25 + 同 PR 隔离防泄漏） | 否 | 否 | **是** |
| 轻量单机常驻守护 + 盲测/Harbor 导出 | 否 | 部分 | **是** |

---

## 总体架构

```mermaid
flowchart TB
    GH["GitHub 新合并 PR 流"] --> Watch["Watch & Queue<br/>(GraphQL 1k 二分 + SQLite WAL)"]
    Watch --> Select["AST 候选筛选器<br/>(难度下限 + Pytest 节点映射)"]
    Select --> Pkg["不可变任务打包<br/>(base.tar.gz + reference.patch + tests.patch)"]
    Pkg --> PreCal["零 Token 预校准<br/>(baseline=FAIL, gold=PASS)"]

    Mem[("制题避坑记忆<br/>(双语 BM25 + 同 PR 隔离)")] -.-> Author
    PreCal --> Author["制题与反例变异体合成<br/>(公开契约 + 局部错误 Mutant)"]
    Author --> Drift["门控 3：确定性门禁<br/>(防泄题 + AST 反测试稀释)"]
    Drift --> Cal["离线校准 + 门控 2：独立红队<br/>(检测 weak_verifier / Reward Hacking)"]
    Cal --> Probe["门控 1：盲测契约探针<br/>(仅只读基线源码 + 公开题面)"]
    Probe --> Review["独立审核员<br/>(accept / revise / reject)"]
    Review -- "修订题面 / 返工" --> Author
    Review -- "蒸馏避坑经验" -.-> Mem

    Review -- "accept" --> Freeze["内容寻址冻结发布包<br/>(SHA-256 校验)"]
    Freeze --> Export["盲测工作区 / Harbor 导出"]
    Freeze --> Trials["配对盲测求解<br/>(严格隔离，仅含基线 + TASK.md)"]
    Trials --> Arb["门控 4：匿名分歧仲裁器<br/>(MODEL_FAILURE / JUDGE_BUG / SPEC_AMBIGUITY)"]
    Arb -- "回流审计经验" -.-> Mem
    Arb --> Report["纯净计分报告与 index.json"]
```

---

## 快速开始

### 1. 安装

需要 **Python 3.11+**，核心包无任何第三方运行依赖：

```bash
git clone https://github.com/chilltongx/stoiceval-live.git
cd stoiceval-live
pip install -e ".[dev]"
```

### 2. 无需 API Key，2 秒跑通全链路离线 Demo

内置的离线 Demo 会在临时目录创建一个真实 Git 仓库与 Bug 修复提交，完整跑一遍「打包 → 零 Token 预校准 → 制题与 Mutant 合成 → 独立红队 → 盲测探针发现缺漏并驱动审题修订 → 冻结发布 → 双求解器盲测 → 匿名分歧仲裁」全流程：

```bash
python examples/demo_offline_pipeline.py
```

### 3. 接入真实 GitHub 仓库与任意模型/Agent

配置任意 OpenAI 兼容 API（OpenAI / OpenRouter / DeepSeek / Gemini / vLLM 等），并确保本机已登录 `gh` CLI 或设置 `GITHUB_TOKEN`：

```bash
cp .env.example .env
export STOICEVAL_API_KEY="sk-..."
export STOICEVAL_API_BASE="https://api.openai.com/v1"
export STOICEVAL_MODEL="gpt-4.1"
export STOICEVAL_LANG="zh"  # 支持 en（默认）或 zh
```

单轮运行（扫描 → 筛选 → 制题 → 四重质检 → 冻结）：

```bash
stoiceval-live cycle \
  --repo pallets/click \
  --state .stoiceval/state \
  --out .stoiceval/out \
  --per-repo 1 \
  --prepare-only
```

挂载任意外部 Coding Agent CLI 进行 Docker 断网双盲评测：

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

单机常驻监听：

```bash
stoiceval-live follow \
  --repo pallets/click \
  --repo encode/httpx \
  --interval 900 \
  --state .stoiceval/state \
  --out .stoiceval/out
```

导出经 SHA-256 校验的纯净盲测工作区或 Harbor 任务包：

```bash
stoiceval-live export-blind .stoiceval/out/index.json click-3021 /tmp/click-3021-blind
stoiceval-live export-harbor .stoiceval/out/tasks/click-3021/<fingerprint>/release /tmp/click-3021-harbor
```

---

## 本地测试

```bash
ruff check src tests examples
pytest
```

## 许可证

[MIT](LICENSE)
