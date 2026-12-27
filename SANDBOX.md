# StoicEval 沙箱与判分协议 v2

同一份提交应能在固定题包和镜像中得到可复核的判决。系统分别记录 Agent 是否正常结束、截止前是否已交付、阅卷是否取得有效结果。环境异常保留原始记录，不能当作零分。历史分数不原地升级。

## 1. 从哪里运行

- 本仓库的 `stoiceval-live` 提供冻结、试点和离线回执审计。使用 Python 3.11 以上版本。
- 多 PR 发布任务使用相邻的 `coding-agent-eval-lab/datasets/live-pr-maintainer`。以下命令在该目录执行。独立分发时应一并提供配套的 `sandbox_receipts.py` 和 `maintainer_layout.py`。运行时使用已有本地 Docker 镜像。
- 历史 Coding 和 Dream 试验使用 `kernel-agent-lab/experiments/github-taskset/live_runtime.py`。已有批次保持原编号、原协议、原成绩。不同协议不能共用结果目录。

先在本地 Docker 环境中运行无模型的合成任务。镜像需要 Python、Git、tar 和 pytest。此命令使用自带的固定动作测试提交和复判，既不连接模型也不产生模型分数。

```bash
python verify_sandbox_flow.py --image "$IMAGE" --out "$NEW_FIXTURE_DIR"
stoiceval-live sandbox-audit --run-meta "$NEW_FIXTURE_DIR/attempt/run_meta.json" \
  --out "$NEW_FIXTURE_DIR/audit.json"
```

## 2. 先验证环境，再启动模型

```bash
python run_maintainer_agent.py "$TASK" --docker-image "$IMAGE" \
  --run-dir "$NEW_PROBE_DIR" --preflight-only
```

预检在一次性离线容器中执行冻结的参考发布。控制端核对真实用例、必测项、分支与机械分。参考解不能取得满分、缺少指定测试、必测项跳过、编译或执行出错时，记录 `NOT_EVALUATED`，不启动模型。预检通过只表明当前题包的已知检查通过，未覆盖的新回归仍走 [独立复核](MAINTAINER.md#6-标准答案之外的回归)。

Rust 使用 `--rust-toolchain "$RUST_RO"` 提供只读 cargo 和 rustup。旧的 `--cargo-seed-target-dir` 不再导入既有 target 或 ccache。新依赖种子由公开基线在独立容器中生成，只用于阅卷，按基线、题目配置、镜像与构建脚本校验。每次验证先把只读种子复制到新的临时目录。默认完全冷启动。内存限额需容纳编译器与临时盘。

在可信校准样本上比较基线、参考发布、错误全合。下例要求参考解 100 分，其余两种 0 分，适用于已确认存在阻塞候选且全合得零的题。组合题以各自的元评测矩阵为准。

```bash
python replay_sandbox.py "$TASK" --image "$IMAGE" --out "$NEW_MATRIX_DIR" \
  --mode both --repeats 2 --cpus 4 --memory 32g --timeout 3600
```

Rust 回放另加 `--rust "$RUST_RO"`。同一组中每个输入的用例 ID 摘要、各状态计数、结果摘要与分数都要一致。任一异常停止该组。已有回执仅能在相同输入下复读，重新实验使用新目录。Pytest 预热只编译依赖字节码，Rust 预热只用公开基线并清除工作区包。预热效果以实测为准。

## 3. 交付与复判

解题容器只看到本题公开内容、执行工具、临时工作目录及必要运行时。工具循环通过宿主侧的模型代理请求模型。阅卷容器断网，只拿基线、候选源码补丁和可执行测试。标签、作者答案、拒合理由和评分不随测试一起挂载。待测代码与测试同进程时仍能接触执行所需的测试数据。解题在此之前已终止，阅卷输出不回传给解题方。

- **交付**。在 release 分支提交代码，再原子写入完整 decisions.json。允许多次更新。控制端通过只读容器按最初固定的分支提交提取交付物。正常退出时可以在写入方停止后收集最终状态。达到时限仅使用已在截止前采集完成的最近一份有效快照。文件已写入但未完成采集不保证入选，应尽早提交。聊天回复不替代文件。
- **时间**。解题容器创建与清理分别记账。工具循环的 `--max-turns` 按 Responses 轮次执行，Pi 和 Codex CLI 的轮次为观测值，主要硬预算是墙钟时间。不同 Harness 分组比较。解题预算与 `--verifier-timeout` 独立。
- **结果**。`outcome.completed`、`submitted`、`deadline_delivery`、`infra_error` 和 `strict_eligible` 分列。正常结束未提交记未交付。超时但存在有效提交时可生成交付诊断，正式试点仍按预注册规则排除异常配对组。环境异常的交付字段为空。旧主机模式仅作历史诊断。
- **历史**。`run_meta.json` 和 `grade.json` 是当前视图。只读采集结果在 `submissions/<id>/`，实际判卷副本在 `grading/`。每次成功复判追加 `revisions/NNNN.json`，记录上一版本和变更原因。校验和可发现文件不一致，不能作为独立签名或远程证明。

仅对已封存的探索性提交执行复判。使用原题包、镜像、同一依赖种子和同一 Rust 工具链。复判失败时保留当前判决。正式试点须按变更后的完整新计划重新评估整组。

```bash
python run_maintainer_agent.py "$TASK" --run-dir "$RUN" \
  --regrade-reason "复验隔离构建结果"
stoiceval-live sandbox-audit --run-meta "$RUN/run_meta.json" --out "$NEW_AUDIT"
```

审计支持多条 `--run-meta`。新记录逐条核对提交摘要、成绩视图和版本链。旧记录缺证据时为 historical_unverified，旧成绩冲突为 invalid。只有全部满足严格检查才返回 PASS。通过审计只说明证据自洽，不代表题目答案已由人独立确认。

## 4. 盲测与经验隔离

- Maintainer 正式试点要求新版计划和 Docker 回执。保持既有匿名换序和双人复核流程。批次脚本写入独立的 eval-sandbox-v2 目录，历史尝试另存。汇总使用完整配对的机械结果，缺少裁判分时 AdjScr 为空。外部复核默认关闭。明确启用 `--public-triage` 或 `adjudicate --judge-model` 时，裁判只接收公开 diff 片段和提交理由的指定字段，返回分诊意见。仍须确认项目允许这些公开材料和自由文本交由所选模型处理。
- Review 默认不注入经验。显式传入 `--memory-dir` 后，批次开始前冻结选择，排除本批的题和 PR，核对来源、记录与提升时间，仅发送固定通用模板。结果单列，不能与无记忆组混为正式盲测成绩。
- Dream 求解器默认无记忆。启用时只接收显式指定的 solver 快照。Live 模式要求已核实的来源时间、轨迹结束时间和经验创建时间在切分点前，另记快照冻结时间。历史按合并日期复盘显式指定 `source_replay`，不能解释为 Live 成绩。原文引证、留出名单、管理记录和归档自带的 search.py 不进入工作区。
- 旧版 Coding 的 macOS 试验先复验参考补丁。可以写入 .stoic-submit 请求提前封存，超时后不再收集工作区补丁。常规退出照常收集最终源码。
- 本仓库 Track 1 的 `cycle` 和 `follow` 保留外部命令适配器。`--docker` 只隔离阅卷。`--solver-image` 另外启用离线解题容器，适合镜像内已安装的本地求解器。此模式不向容器继承宿主环境，不提供在线模型连接。通用命令没有中途提交协议，超时不会把残留补丁算作正式交付。主机 CLI 和进程内回调不能作为容器隔离证据。
