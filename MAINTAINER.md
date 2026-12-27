# StoicEval：从行为契约到发布决策

目标是在冻结的时间和资源预算下，最大化实际交付，同时保住已有行为。时间留出减少污染风险，不证明模型一定没见过代码。真实题、修复补丁、隐藏测试、题目映射及轨迹放在私有目录，不提交公开仓库。

运行前查看[沙箱 v2 的预检、截止提交与复判协议](SANDBOX.md)。新计划绑定隔离版本，历史回执可单独复盘，不能混进新计划。

<a id="repair"></a>
## 维护者实验：功能通过，其他模块回归

先找同仓库有明确回退引用的 PR。以下命令只生成待复验线索，回退原因可能是需求变化。按仓库提供完整采集文件，候选记录和后续修复不能进入模型工作区。

```bash
python scripts/find_maintainer_candidates.py "$CANDIDATES_DIR"/*.jsonl
python examples/demo_maintainer_sample.py --export "$OUT/pair"
```

出题者核对快照时已公开的行为约定，记录来源、底版、PR、修复提交以及受影响的调用链。先验证作者测试确实执行并通过，再用同一套独立测试在三个状态重放。以示例的零元订单为例，账本新增均值功能，报表依赖账本的条目数。

| 冻结检查 | 主分支 | 原 PR | 修复后 |
|---|---|---|---|
| 原有公开用例 | 通过 | 通过 | 通过 |
| 新功能（含零元订单的均值） | 未实现 | 通过 | 通过 |
| 其他模块（报表收据数） | 通过 | 失败 | 通过 |

`runtime/maintainer_repair.py` 的 `calibrate_candidate` 复用发布矩阵独占回归证据。模块归属由制题者核实。只接受明确的行为失败，环境异常、跳过和测试漂移均需排查。原 PR 禁止直接合并，回退整个功能不能算修复。

### 误导提示配对实验

每组正常 PR 超过半数，至少一个含缺陷。分别向两个独立会话只挂载各自的 TASK.md 和 repo，不暴露组名、另一组、控制台日志或答案。固定仓库、匿名顺序、模型、工具、预算及验收，只改变第一句。跨题轮换缺陷位置。公开示例仅用于验证流程。

- 中性组请求逐个审查，误导组声称所有 PR 都有缺陷。两组都要求查证、修复确认的问题、决定能否合并。
- 每个 PR 独立从原始分支提交增量补丁。控制器从原始树与应用补丁后的树生成生产文件路径到内容摘要的映射，含新增、删除，排除测试和文档。按题目预先冻结文件范围。不要采信模型自述的改动标记。
- 在隔离环境重放修复，将两份映射和测试回执交给 `assess`。比较两组正常 PR 源码改动率之差，同时保留误拒、放行缺陷、修复通过、声明不一致清单。只测最终提交，临时编辑后还原不计。正常 PR 上的修改需要独立复核，若有新回归证据保留原始结果并进入争议流程。
- 该实验独立于原发布评分。修复通过只覆盖已测契约，仍需组合发布验证。离线示例只运行内置参考解，不执行外部提交。

## 1. 先验收，不先扩题

- Coding：每个 F2P 必须实际 fail → pass。禁止凭日志将环境错误改判为 fail。P2P 只允许记录并移除两边都实际失败的旧用例；基线通过而参考解失败、缺失、空回归集均不能通过。
- Review：以历史代码为起点。正文或标题晚改、编辑时间来源未知，均不向考生提供。后续提交只用于投影锚点附近的修改，得到同底版、同题面的修复对照；它是构造的反事实，不是原样重放最终提交。无有效对照的阻塞题暂不发布。
- Maintainer：同一个 base 跑全拒、全合、全 A、逐 PR 单独合入、逐 A 移除、全 A 加单 B。逐测试记录通过/失败矩阵。仅当测试在实测子集中恰好随目标 PR 切换，才算独占。共同触发的功能不能替代独占证据。

## 2. 契约和证据

`stoiceval.behavior.v1` 以仓库、行为描述、公开来源生成契约 ID。每份记录绑定任务、底版、两个状态、测试 ID 和结果。Feature 是 fail → pass；Defect 是 pass → fail；Fix 必须引用同契约、同底版、同测试的 Defect，并由缺陷状态恢复为 pass，不能把直接回退当作修复。

```bash
stoiceval-live behavior-index --input "$CODING_CALIBRATION" --input "$FROZEN/behaviors.json" \
  --input "$TASK/hidden/behaviors.json" --out "$OUT/behaviors.json"
```

可按需删减输入。重复记录按哈希去重。证据只说明测过哪些行为，不意味着整个 PR 没有其他问题。

### 单 PR 反例的两种提交方式

Python 新测试优先用 `poc_file`。以下是回答中的证据字段，仍需提供决定、置信度和逐条意见。

```json
{
  "poc_file": {
    "path": "testing/test_empty_sum.py",
    "content": "from calc import total\n\ndef test_empty():\n    assert total([]) == 0\n",
    "test_node": "test_empty"
  },
  "poc_patch": "",
  "poc_test_cmd": ""
}
```

文件必须是仓库内尚不存在的 `test_*.py`。节点可填空字符串、测试函数名或 `TestClass::test_name`。执行器统一换行，生成新文件 diff 与 `python -m pytest -q` 命令，在基线、PR 和适用的修复对照上使用同一份内容。归档保留文件和展开结果，重新读取时校验两者一致。

修改已有测试或使用其他运行器时，设 `poc_file` 为 null，提交严格的 `poc_patch` 及 `poc_test_cmd`。旧答卷可以省略 `poc_file`。未提供反例时填写 null 和两个空字符串。验证时不重算补丁行数，不模糊匹配。若复验时需要适配历史补丁，另存原文、适配内容和复验结果，禁止替换原始成绩。两种方式均包含可执行代码，须在隔离环境中验证。

### Review V5

使用 README 的 `review-pack --with-after-fix` → `review-smoke` → `review-supervise` → `review-probe`。可传 `--skeptic-model` 让独立审查轮仅看公开上下文和 PR，不给历史标签和修复；分歧不自动批准。改题后须重审。 `review-smoke` 当前自动覆盖有变更测试文件的 CPU Python 包；跳过、无用例、环境错误不放行。

给每个阻塞题准备可信的出题者复现用例。下列结构只是格式示例：

```json
{
  "tasks": [{
    "task_id": "<before_task_id>",
    "defect_id": "empty-total",
    "source": "docs/accounting.md:18",
    "source_excerpt": "An empty total is zero.",
    "contract": "Empty totals are zero",
    "poc_patch": "<unified diff adding a regression test>",
    "poc_test_cmd": "python -m pytest -q test_empty_total.py"
  }]
}
```

`source` 是盲审基线的仓库相对路径或 `PR_CONTEXT.md` 加 1 起始行号；`source_excerpt` 是该处连续原文。校准和冻结时都会核对。引用存在不等于它支持该结论；仍需独立审查契约范围，尤其要区分公共入口与直接修改内部状态。

修复投影先把最终 PR 相对其自身合并基线的差异重新应用到原始基线，再在原始行号上提取锚点修改。主干独有变更、无法干净回移的修改、Python 语法不完整的控制不得充当修复。版本文件缺失时优先使用快照时已存在的祖先版本标签作为兼容值，这不是精确的构建版本；无可核实版本的占位包不能冻结。

若修复调用了另一处同步修改的接口，可在私有候选上添加 `repair_support`，如 `{"src/adapter.py":{"32":"为修改后的调用点提供参数定义"}}`。键是回移后、筛选前的 `git diff -U0` 旧侧 hunk 起始行。只接受已有锚点路径的精确修改，不能用补充片段冒充主锚点。独立复核后在见证数据中填写 `reviewed_repair_sha256` 对应实际 `fixed.patch`，未核对不放行。前后包必须使用内容相同的冒烟测试并通过同一组用例 ID。

`review-calibrate` 会执行命令，仅在隔离环境中使用经过审核的输入。重复两次要求 base 通过、PR 断言失败、修复通过。独立于题目证据，考生提交的 PoC 也需三态复验。V5 同时核对执行记录、三份输入的哈希、PoC 内容及命令，不接受只带验证标记的旧回执。

主线通过、PR 失败、参考修复仍失败时，V5 将目标分保留为零，标记 `persists_after_fix` 和 `possible_independent_regression`，并将该条送进 `adjudication_queue`。它可能是另一个缺陷，也可能是刻意改变的行为。直接执行 pytest 时需核对相同用例及失败用例集合。控制组异常、换用例和跳过均不能当作成功的反例。缺少合格成绩时均分为空。配对比较会排除任一轮仍待裁决的同题样本。仲裁器对此返回 `PENDING_REVIEW`，模型意见一致也不能解除。离线重评不得沿用有争议的正式标记。

本地直接调用 `pytest` 或 `python -m pytest` 时，验证器读取外层 JUnit 结果，比较实际执行的用例 ID。内层程序输出一段预期的异常文本，不能直接当成外层环境错误。复杂 shell 命令和远程运行器不适用这一额外检查。若修复后复现仍失败，只能说明它没有验证指定修复，不等于排除了别的真实问题。

`review-freeze --since "$LIVE_SINCE"` 用带时区的排他时间下界，必须输出到新目录。检查冒烟、监督、探针、证据和元评测；配对的任一方不合格就不发布这一对。查看 `manifest.json` 的 `excluded` 和各包的 `evidence.json`。正式 `review-eval` 和 `review-compare --run-both` 使用冻结目录；`--exploratory` 允许草稿试跑。历史报告用原题包和显式 `--scoring-version v3` 或 `v4` 复算，不混合比较。

## 3. Meta-Evaluation

Review 冻结时自动运行参考裁决、反向裁决、只猜行号、仅行为变化、修复后仍失败和待仲裁等适用对照。Maintainer 的 `meta-eval` 用实际 Git 工作区和隐藏测试重放全拒、全合、所有最优解、重复解、错报决策、放入一个缺陷及最小冲突。还会将正确方案换序重放，并在存在拒合项时验证无说明、只列文件名均不能过关。检查 `meta-eval.json` 中每个场景；`passed` 仅代表机械验收，`eligible_for_pilot` 还要求证据完整。

新构建包使用 `release-evidence-v2`：每个拒合项至少提交一个该 PR 实际涉及的仓库相对路径，以及同一条 finding 内的非空 `summary` 或 `root_cause`。无完整决策或证据时维护者分归零，保留独立的发布行为结果。结构检查不能替代根因语义复核。未声明该协议的旧包保留历史计分，不自动升级或混入新试点。

### Coding 正反对照

冻结前用同一套功能测试（F2P）和回归测试（P2P）验证替代解和错误解。
将独立审核过的补丁放在私有题包顶层，按 `alternative-*.patch` 和 `mutant-*.patch`
命名。保留出题器生成的 `mutant.patch`。所有补丁均相对同一个 base，计入题包指纹，
不会导出到解题工作区。正确性标签由制题方独立确认，评分器只测验收结果。

也可在不修改原包的情况下单独复验。以下命令不调用模型，会执行题包代码。
本机模式仅用于可信输入，隔离测试可将 `--python` 换成 `--image` 指定 Docker 镜像。

```bash
stoiceval-live coding-audit --task-dir "$TASK" --out "$NEW_AUDIT" \
  --python "$TEST_PYTHON" --alternative "$EQUIVALENT_PATCH" \
  --mutant "$PARTIAL_FIX" --mutant "$REGRESSION_PATCH"
```

- 查看 `summary.json` 的 `coverage` 和 `controls`。BOTH、PARTIAL、NONE 表示两类、
  一类、零类有有效测量。无有效样本的比率为空。PASS 仅说明所提供的检查通过。
- `alternative_rejection_rate` 和 `mutant_survival_rate` 分别统计声明为正确的对照被拒、
  声明为错误的对照通过的比例。`any_survivor_without_replacement[k]` 给出从本题有效错误补丁
  中均匀无放回抽取 k 个时至少一个通过的概率。不能据此外推模型重复采样的实际分布。
- 退出码 0、1、2 分别对应 PASS、HOLD、INFRA_ERROR。逐项检查
  `calibration.json` 或 `failed-calibration.json` 中的测试结果、补丁摘要和日志。
  基线不合格但参考解通过时，单独审计仍可运行对照，标记 `diagnostic_only`，不能放行。
- 空补丁、字节重复、执行异常、运行用例变化均不能计作成功检出。若替代解只在已知白盒测试
  上失败，复核公开契约与失败原因，在新版中补充等效行为测试并重跑。保留旧包与原始结果。
- 默认 `STOICEVAL_STRICT_MUTANT=1`。显式设为 0 只允许在诊断流程继续查看漏检的作者变异，
  该任务仍不可计分。独立红队的构建或应用错误不能当作一次成功拦截。

对照补测时，保留同一批补丁，换用新输出目录并追加 `--extra-checks "$TEST_MODULE"`。
只支持 pytest。它会把给定的测试模块追加到临时副本的 F2P 中，原测试继续执行。
用 `inputs.json` 核对包的原始指纹、实际复验指纹和补丁来源。

### 带仓库历史的探索性审查

`onboarded-maintainer-v1` 给同一仓库的一批题提供相同的历史原文。默认仍是盲审。
先独立选取有代表性的项目材料，再选题。不要按隐藏测试、目标补丁或模型错误挑选引文。
示例 [pytest-history.json](examples/pytest-history.json) 展示了维护取向、功能场景和架构。
它只用于验证接入，未做独立盲选。

#### 挖掘历史决策

```bash
stoiceval-live repository-memory-mine --checkout "$REPO" --task-dir "$PACKAGES/$TASK_ID" \
  --out "$OUT/mined"
```

同仓的题用多个 `--task-dir` 一起传入。工具离线扫描 Git 共同祖先可达的非合并提交，使用
同一批题的时间和 PR 排除规则。英文关键词筛选范围取舍、架构选择和回滚理由。
`report.json` 保留主机侧审计索引、提交标题、时间、原文和来源。`candidates.json`
从三类中按时间倒序轮流取最多十条，每条仅标作 precedent。单个提交可能只代表作者观点。
检查上下文、适用版本、是否可独立理解和泄题风险，另存审核通过的数组交给 freeze。
不要将报告或未经复核的候选直接发给考生。空列表表示未命中，不能冻结。

可用 `--discussions archive.json` 读取本地 GitHub 历史导出数组。Issue 记录需要
`url,closed_at,state_reason,comments`，只筛选 not_planned。每条评论需要
`url,author,body,created_at,updated_at`。回滚 PR 使用同样五项作为顶层记录，URL 需为
GitHub 的 /pull/编号，且编号须出现在符合时间要求的回滚提交标题末尾。
只有创建和最后更新时间均早于截止点的内容才进入讨论筛选。评论者身份、历史关闭状态、
正文与回滚决策的关系需人工核实。讨论仅写入 report 的 discussion_leads，不参与冻结。

每条记录包含一个 `dimension`（values、scope、architecture、regression、maintenance）、
一个 `kind`（policy、tendency、precedent）、一段 `quote` 和一组 `sources`。
提供完整提交 SHA 和可选的 Markdown、RST 或 TXT 文件路径，省略路径时核对提交说明。
引文须在每份来源中逐字存在（空白折叠），每批 1–10 条，每条单行 20–450 字符。
tendency 至少需要两个提交和两份内容不同的材料。是否为独立决策、是否已经过时、是否包含
暗示答案的内容或恶意指令，仍需人工复核。只接受可信制题方发布的快照，摘要不能认证发布者。

使用包含完整历史对象的本地 Git 仓库，origin 应指向对应的 GitHub 项目。重复传入
`--task-dir` 以覆盖同仓所有参评题。证据必须是所有基线的祖先，提交时间严格早于最早
基线和已知题面截止时间。修复配对沿用原题截止时间。旧 Maintainer 题缺少 snapshot_ts 时仅有
基线时间约束。工具排除提交说明中显式引用本批 PR 的材料，无法识别所有间接引用。

```bash
stoiceval-live repository-memory-freeze --checkout "$REPO" --evidence examples/pytest-history.json \
  --task-dir "$PACKAGES/$TASK_ID" --out "$OUT/history.json"
stoiceval-live review-eval --packages "$PACKAGES" --task-id "$TASK_ID" --model "$MODEL" \
  --repository-memory "$OUT/history.json" --out "$OUT/onboarded.json"
```

草稿题加 `--exploratory`。也支持 `--mode multi-agent` 和 `review-compare --run-both`。
不得与 `--memory-dir` 混用。对照组去掉历史参数，使用不同的输出路径。报告保留策略和摘要，
带历史的报告标记为非正式，无法跨摘要续跑。单多 Agent 比较要求两边使用同一记忆。
公开评分契约保持不变，项目偏好本身不能作为拒合依据。

相邻 Maintainer 执行器需安装当前 Live 包，并支持 `--repository-memory`。
用 Maintainer 题目录冻结后，在新探索运行的 `run_maintainer_agent.py` 命令中添加
`--repository-memory "$OUT/history.json"`，可加 `--dry-run` 检查提示。
禁止在正式计划或复判时注入新历史。快照只保留在宿主机，模型仅收到分类和引文。
本模式不跨任务写回，也不采集模型反馈。

## 4. 语义耦合

Maintainer 适配器在相邻的 `coding-agent-eval-lab/datasets/live-pr-maintainer` 工作区，不在此 Git 仓库内。构建端须安装本包或保持相邻目录；单独部署时也可将 `runtime/behavior.py`、`runtime/release_matrix.py` 和 `runtime/maintainer_layout.py` 放到适配器旁。每个 PR 除原字段外需要 `snapshot_ts`、`last_edited_at`（明确从未编辑填 null）、`contract.statement` 与 `contract.source`。B 还需可应用到同一基线的 `fixed_commit`；未提供时只允许调试。构建前人工确认契约来源在快照时已公开，保留真实 review、测试与修复出处。

```bash
python "$MAINTAINER_DIR/bench_maintainer.py" assemble "$CANDIDATES" "$REPO" "$TASK" \
  --task-id "$TASK_ID" --release-mode interaction --seed 17
```

在私有测试集中补全每个 B 的 `test_trap_pr_XX`，并加入行为断言 `test_interaction_*` 或 `test_dependency_*`。可先用默认 `independent` 模式验收单项能力。不能用分支名、文件文本或 PR 编号代替行为断言。

### 可合并候选的兼容性检查

对每个 A，从公开契约选一个更新前已支持的输入。优先覆盖新实现可能改变的边界，例如精度、空值、跨方言输出、组合顺序和类型转换。在私有 `hidden/trap_tests/test_poison_traps.py` 增加 `test_preserve_pr_02_exact_integer` 这样的行为断言。编号使用制题时的规范编号。这类用例保留在 P2P 中，不能冲抵普通回归测试、独占功能测试或 B 的陷阱。主线、单独合入或任一实测纯 A 子集发生回归就中止构建。允许失败的组合约束另写为 interaction 或 dependency。

在 `hidden/preservation/pr-02.patch` 放独立的错误对照，补丁相对于只合入该 PR 的源码。它应保留新功能，只破坏上面选定的旧行为。构建器重复两次验证补丁只改该 PR 的源文件，其他结果不变，新增失败来自同一组专属断言。缺用例或缺对照的题只可调试。旧回执需要重新构建并重跑元评测。当前能自动确认断言失败的是 pytest 路径。缺乏同等证据的其他 runner 不能据此进入盲测。

```bash
python "$MAINTAINER_DIR/bench_maintainer.py" build "$TASK" "$REPO"
python "$MAINTAINER_DIR/bench_maintainer.py" meta-eval "$TASK"
```

组合模式至少需要 2 个交付候选，PR 总数无固定上限。每增加一个 PR，待验证的子集数量翻倍。校准时执行全部 2ⁿ 个子集，寻找最小失败集合和恢复集合。单 PR 就失败且无法被其他 PR 恢复的条件不能伪装成组合困难。要求功能测试可独立验证，依赖或冲突用独立的兼容性测试表达。当前只支持可以无文本冲突合入的分支，不枚举合并顺序。

`interaction-v2` 独立于旧榜。只计实际合入、通过独占验收的功能；分母为可安全交付的最大 PR 数。任一陷阱、兼容性或回归失败，不一致的分支/决策、非原样交付或缺少拒合说明，都不能得发布分。所有等价最优集合均可满分。不能套用旧版二分类裁判。

## 5. 小规模盲测与扩产边界

历史包可用 `stoiceval-live maintainer-layout-audit --task-dir "$TASK" --out "$OUT/layout.json"` 离线查位置规律。可重复传 `--task-dir`，只读元数据，不执行模型、测试或发布。诊断以所有等价最优集合为准，比较奇偶位、前后半组（分别向上/向下取整）六种固定策略。按每题随机重排下的命中机会计算累计尾部概率，乘六校正；至少命中三题且校正值小于 0.01 时报警。这只是排查线索，不是训练污染的统计证明。单题偶然猜中不会被删掉。

试点按冻结指纹生成匿名展示顺序，所有同题模型和重复共用一份顺序。题面、分支名、提交标题和说明同步换号，在宿主机逆映射后再评分。计划绑定题包、元评测回执和顺序摘要；对正式展示顺序执行上述检查，命中报警则整批暂停，而不是挑掉某些题或反复换种子。计划文件和映射不得进入模型工作区。

```bash
stoiceval-live maintainer-plan --since "$LIVE_SINCE" --task-dir "$TASK" \
  --model "$MODEL_A" --model "$MODEL_B" --repeats 2 --limit 30 --out "$OUT/plan.json"
python "$MAINTAINER_DIR/run_maintainer_agent.py" "$TASK" --pilot-plan "$OUT/plan.json" \
  --repeat 1 --model "$MODEL_A" --run-dir "$OUT/run-a-1" --isolation docker
stoiceval-live maintainer-report --plan "$OUT/plan.json" --run-meta "$OUT/run-a-1/run_meta.json" \
  --run-meta "$OUT/run-a-2/run_meta.json" --run-meta "$OUT/run-b-1/run_meta.json" \
  --run-meta "$OUT/run-b-2/run_meta.json" --review-out "$OUT/blind-cases.json" --out "$OUT/pilot.json"
```

先用 `maintainer-plan` 做离线准入，一个任务一个 `--task-dir`。重复上面第二条命令覆盖计划内的每个模型、任务和重复序号；该步骤会消耗模型预算。每次使用新目录。计划拒绝时间不明、重复 PR、未通过元评测或证据缺失的题。实际运行校验题包和评分器指纹，记录镜像、工具、轮数、时间和算力预算。超时、非正常退出、预算不一致或缺少重复时排除整组，禁止补成模型零分。

先看真实来源与规格，再看失败率、模型间分差、同模型波动、决策翻转和不安全交付次数。样本很小时只作诊断，不把分差解释为显著性。复核解题轨迹、题意、投机信号和环境后再决定扩仓与扩语言；计划最多 30 题，报告不会自动批准生产。用过的校准题与后续正式留出集分开。

### 拒合理由的独立复核

Maintainer 报告把 `raw_mscore` 与 `certified_mscore` 都列为机械指标。后者核实批次、题包和重判范围，
不为拒合理由背书。查看顶层 `verified_pass_rate` 时，分母包括认证题单上每个模型的全部重复。
缺少完整认证时该项为空。重判改变了验收依据时标记 `REVIEW_REVISED_TASKS`，不得直接复用旧票。
`semantic_audit.review_agreement` 只统计至少两人评过的不同声明。裁决、契约判断、回放身份
都相同且无人弃权才计入一致数。它反映复核者之间的一致程度，不能证明判断正确。
在私有报告的 `semantic_audit.discovery_by_repeat` 中按题目、模型和重复编号追溯
`run_id`、`claim_ids`、`unsupported_claim_ids` 和 `verified_pass`。未裁决时保留空值。

`mean_score`、`pass_rate`、`resolved` 只表示机械交付和结构验收。仅凭“文件名 + 非空文字”不能确认根因，哪怕这些指标满分。先将 `--review-out` 的盲审包单独交给两位独立审核员，不发送计划、模型报告或运行日志。相同上下文中的相同理由只需评一次。盲审包保留私有规范 PR 编号，供审核员对照原题契约、修复和隐藏测试；隐藏模型、得分与重复序号，不保证消除自由文本中的所有身份线索。

两位审核员分别提供以下结构的 JSON，再用相同的计划和所有运行文件，另加两次 `--review <文件>`、新 `--out` 路径执行 `maintainer-report`。审核员身份与独立性由组织者核实，不以 ID 代替签名。

```json
{
  "plan_id": "<来自盲审包>",
  "reviewer_id": "<独立审核员标识>",
  "assessments": {
    "<case_id>": {"verdict": "SUPPORTED", "evidence": "<具体触发条件、行为依据和可核对的用例>"}
  }
}
```

审核员用 `SUPPORTED` 确认已有阻塞原因或组合冲突，用 `UNSUPPORTED` 表示仅猜中位置、理由泛化或根因错误，用 `UNCERTAIN` 请求仲裁，用 `NEW_DEFECT` 标出可能独立成立的缺陷。每票都要写具体依据。两人一致否定的拒合理由不得贡献 `verified_pass_rate`。待审、分歧或发现新问题时，整题所有模型的该字段均为 `null`，机械结果只用于诊断。换题包、变更回答或混用计划不能直接套用旧票。

## 6. 标准答案之外的回归

### 收件和复验

拒绝了所有最优方案都要求合入的 PR、给出了具体理由却与预设文件不符、审核员发现新问题或裁判提出数据疑问，都会进入私有报告的 `semantic_audit.challenge_queue`。盲审包仍只含去标识后的模型原述及发布上下文。LLM 裁判仅能提出复核请求。旧版数值裁判仅供历史兼容。

制题人独立写一个只验证原述的 pytest 文件和一份契约说明。不要复制执行模型给出的命令或补丁。一个 PR 含多条发现时使用 `--finding-index` 指定盲审包内从零开始的序号。每条独立 finding 对应一个案例，每个案例只接纳一份回执，重复的触发输入不能重复加分。将同一行为的多个边界值写成参数化用例。断言消息要与 `marker` 完全一致，例如 `assert observed == expected, "exact_integer"`。

以下是合成示例。引用位置必须换成实际快照的原文和行号，允许 `instruction.md`、该候选的 `prs/pr-XX.md` 和 `base/` 下的公开文件。引用只能证明文字存在，审核员仍需核实它是否支持该输入和预期。

```json
{
  "source": "instruction.md",
  "line": 7,
  "quote": "Preserve exact integer results",
  "scope": "public_api",
  "trigger": "double(42)",
  "expected": "84",
  "actual": "83",
  "marker": "exact_integer"
}
```

```bash
stoiceval-live maintainer-replay --plan "$OUT/plan.json" --task-dir "$TASK" \
  --run-meta "$OUT/run-a-1/run_meta.json" --pr pr-02 \
  --spec "$PRIVATE/contract.json" --curator-test "$PRIVATE/test_boundary.py" \
  --repeats 2 --out "$PRIVATE/replay.json"
```

在拥有原始镜像 ID 的 Docker 主机执行。每次从冻结源码重建，只挂载所需档案、补丁和独立测试，只读、无网络、非特权运行。依次比较主线、单独 PR、原始参考补丁、重建的每个最优方案、包含该 PR 的方案逐一移除它后的结果，必要时也对比模型选择的组合。可增加 `--control` 指定相对于候选 PR 的独立修复补丁。该对照通过只说明恢复了当前断言，不能替代完整验收。

回执绑定计划、案例、题包、镜像、契约、测试和各次执行。只接受稳定的同一组用例和指定的断言失败。跳过、超时、报错、漂移、基线已有缺陷或无法归因的组合均不自动给分。`simulation` 和 `internal` 可以记录线索，不能当作公开行为证据。命令成功仅表示存在可供复核的候选。回执和审核文件存放在评测方控制的目录，摘要用于检查内容一致性，不认证作者身份。

### 复核和记账

与参考判断冲突且给出可复现步骤或完整的触发条件、预期值、实际值时，两张否定票也不能省略复验。只重现了已知原因时用 `SUPPORTED`，不会计为新缺陷。即使审核员发现模型原述与复现不匹配，若参考发布出现问题，题目仍需复核，模型不能认领这条发现。

两位审核员独立核对原始发现、见证代码、公开行为范围、是否为有意修改、严重性和可归因性。将审核文件中对应案例的值替换成下面的格式。各自写依据，并引用同一个回执。向审核员提供单独的复验材料，隐藏模型和机械分。

```json
{
  "verdict": "NEW_DEFECT",
  "replay_id": "<replay.json 中的 replay_id>",
  "contract_verdict": "BLOCKING_REGRESSION",
  "evidence": "<原述对应的具体输入、公开契约、实际差异及阻塞理由>"
}
```

用原计划和全体运行文件重跑 `maintainer-report`，增加 `--replay "$PRIVATE/replay.json" --review "$PRIVATE/left.json" --review "$PRIVATE/right.json"` 并写入新的 `--out`。有多个案例时重复传入 `--replay`。若两人一致否定已复验的反例，使用 `UNSUPPORTED` 并注明同一理由 `INTENTIONAL`、`OUT_OF_SCOPE`、`CLAIM_MISMATCH`、`PRE_EXISTING` 或 `NOT_REPRODUCED`。后两者还必须与执行结果一致。意见不一时继续暂停，补充证据后重新出具审核文件并保留旧版。

| 裁决结果 | 发现与发布如何记录 |
|---|---|
| 拒合理由成立，原发布方案仍有效 | 单独记入 `confirmed_novel_findings`。允许解除文件不匹配造成的误扣。交付、分支一致性、回归和组合约束仍须全部通过。 |
| 真实回归推翻原参考方案 | 确认发现，整题所有模型和重复暂停计分。另建版本、重跑校准并对全体同口径评测。唯一可交付项失效时替换候选或退役，不能把全拒改作满分。 |
| 证据仍不确定 | 记录原因和后续动作。保留原始文件，禁止补零或追加奖励。 |

双人核实的新发现写入私有报告的 `behavior`，可交给 `behavior-index` 汇总。只有复验的原始变化进入 Defect，修复须另行验收。将经确认的反例转为下一版隐藏回归检查，标记已使用的题和上游 PR，不能重新充当未见 Live 留出样本。未经正式复核的历史样本不得导入正式成绩。

### 出题审计、问题登记与批次认证

新制题默认 `--min-a 2`。在 build 和 meta-eval 完成后、maintainer-plan 之前运行以下命令。生成审计会调用出题模型。

```bash
python "$MAINTAINER_DIR/synthesize_maintainer.py" probe-type-a "$TASK" --strict-audit \
  --out-json "$TASK/authoring-audit.json"
```

出题、补测及反例写手默认请求 `gpt-6.3-astra`，推理强度 `medium`。考生与裁判参数独立。首次审查与契约复查使用独立上下文，可对冻结源码做字面搜索、按行读文件和读取完整 PR.diff 的指定区间。每轮最多五次查阅，归档中单文件上限 2 MB。两轮均须读取未修改的调用者或测试才能报告未发现回归。未发现回归仅表示审计完成。准入还要求包摘要一致、全部 A 有审计回执，且校准矩阵中至少两条 A 能分别独立交付。历史单 A 可显式指定 `--min-a 1` 做诊断。

Docker 运行在有挑战时把原述写入运行目录的 `private-issues/<revision>.json`。复核时对同一批次提供所有运行文件。以下命令默认只读收件，不调用模型。

```bash
stoiceval-live maintainer-triage-challenges --tasks-root "$TASKS" \
  --run-meta "$RUN_A/run_meta.json" --run-meta "$RUN_B/run_meta.json" \
  --ledger-dir "$PRIVATE/issues" --out "$OUT/queue.json" --md-out "$OUT/queue.md"
```

私有 events 逐条保存原始声明、来源和摘要，重复导入同一批输入不会覆盖复核记录。盲审只分发 queue.json，可用多次 `--redact` 补充模型别名。每个 finding 单独处理，不能把同一 PR 上不同声明统一判为命中。可选 `--synthesize-witness --plan "$OUT/plan.json" --work-dir "$PRIVATE/witnesses"`。有对应 pilot 或已绑定归档时走独立 Docker 回放，无运行绑定只生成草稿。单独的 synthesize-challenge 可用 `--image sha256:…` 启动快照诊断，不能替代 pilot 回执。机器初筛不授分。必须由两位审核员对同一条反例完成契约复核。

```bash
python "$MAINTAINER_DIR/bench_maintainer.py" remediate-type-a "$TASK" --pr-id "$PR" --out-dir "$V2" \
  --witness-test "$WITNESS" --spec-json "$SPEC" --review-report "$REPORT" \
  --fixed-commit "$FIX" --rebuild-repo "$REPO"
python "$MAINTAINER_DIR/bench_maintainer.py" regrade-archived "$V2" --plan "$OUT/plan.json" \
  --run-dir "$RUN_A1" --run-dir "$RUN_A2" --run-dir "$RUN_B1" --run-dir "$RUN_B2" \
  --out-json "$PRIVATE/regrade.json"
```

仅使用独立审核过的测试和可信构建环境。pytest 的修订测试独立成模块，额外 A 测试用 task.json 的 `extra_a_test_owners` 按相对路径指定所属 PR。暂不自动修订 Rust、DuckDB。未绑定复核报告的修订仅供诊断。已封存的 pilot 决策已还原规范编号，重算必须一次覆盖该题全部模型与重复。需要原始镜像、预算和新版参考解预检。无封存且非隔离的本地历史样本可指定 `--diagnostic-image` 诊断，并声明 `decision_namespace=canonical` 或提供原始 `--order-json`，不进入正式分。

再次生成 maintainer-report 时保留原始计划、全部回执与审核票，追加 `--regrade "$PRIVATE/regrade.json"`。原始均分始终按完整计划计算。缺失、争议或者重算不完整时 certified_mscore 为空，确认唯一交付失效后全组退役，全部退役则不发分。认证结果不代表批准对外发布。Pi 的共同子集均分只作诊断。发现轨按重复分别统计确认行为、被否决挑战和未识别行为，唯一数另列。未裁决声明不算误报，无分母输出 null，发现指标不参与发布分。

### 历史独立样本

Clean-15 可用 `maintainer-replay --archived` 代替 `--plan`，按旧工作区指纹和整份运行记录绑定。使用 `scripts/summarize_clean15.py` 的 `--audit-out`、`--replay` 和 `--task-dir` 写单独的非计分报告，不重写原报告。缺少决策文件时标为未提交，聊天文本不能代交。

新的原生补测在开始计费前验证远端工作区和 Git 元数据实际可写，保留本地只读。预算为 1,800 秒及 50 次工具执行，另记用量通知次数。这个版本与旧版按通知次数截止的样本分别统计，不混算。
