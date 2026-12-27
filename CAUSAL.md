# Maintainer 制题校准与诊断评分

这条可选路径在 build 后运行。正式排名、原始 grade、单 PR Review v5/v6 和题包导出均保持原样。所有新产物须留在评测侧，放到考生挂载目录之外。只使用受信的题目、出题方探针和评测侧签发的回执。摘要检查漂移，无法认证审核者身份。

## 制题

```sh
stoiceval-live maintainer-draft --task-dir "$TASK" --image "$IMAGE_SHA" --out "$PRIVATE/draft.json"
stoiceval-live maintainer-calibrate --task-dir "$TASK" --spec "$PRIVATE/spec.json" \
  --curator-probe "$PRIVATE/probe.py" --out "$PRIVATE/trial"
stoiceval-live maintainer-standards --task-dir "$TASK" \
  --acceptance "$PRIVATE/trial/acceptance.json" --out "$PRIVATE/standards.json"
```

从 draft.specs 复制一个 PR 对象为 spec。沿用镜像和输入摘要。依据公开契约独立填写下列字段。

- source 取 instruction.md 或 prs/pr-XX.md。line 从 1 开始，quote 必须在该行。contract 说明行为和边界。review_context 的旧意见只做线索。
- defect_id 唯一，mechanism 写因果链，alternative 写竞争解释。每个缺陷单独校准，重复传 --acceptance。每个历史 B 都需覆盖。若 A 出现回归，先保存复现再修订题目，不能混入旧标签。
- states 依次为正确状态、错误状态、负对照状态。good 和 bad 是同一组输入 ID 到预期实测值的字典。guards 列出 PR 侧必须全过的功能保护检查名。

独立审查的 Python 探针从 sys.argv[1:3] 读取源码状态和实验模式，在当前工作目录执行。镜像需要 Python（支持 tarfile data filter）、git、timeout 及项目依赖。每次重建临时工作区，输出单个 JSON。下面是合成的恢复实验回执片段。

```json
{"before":"truthy","after":"explicit","hits":1,"mediator":false,"cases":{"zero":1},"guards":{"new_feature":true}}
```

| mode | 源码 | 状态转移 | mediator | cases |
|---|---|---|---|---|
| base | base | 正确到正确 | false | good |
| pr | pr | 错误到错误 | true | bad |
| restore | pr | 错误到正确 | false | good |
| inject | base | 正确到错误 | true | bad |
| negative | pr | 错误到对照 | true | bad |

每个模式两次独立进程。必须恰好观测一次目标，所有 guards 通过，重复输出完全一致。不能用模式名代替实际观测。当前协议只适合单变量、确定性实验，其他情况沿用独立复核。探针本身需人工确认干预范围和断言含义。失败不得记为考生失分。

## 离线评分

```sh
stoiceval-live maintainer-score --task-dir "$TASK" --standards "$PRIVATE/standards.json" \
  --grade "$GRADE" --out "$PRIVATE/first.json"
stoiceval-live maintainer-score --task-dir "$TASK" --standards "$PRIVATE/standards.json" \
  --grade "$GRADE" --ballots "$PRIVATE/ballots.json" --out "$PRIVATE/reviewed.json"
```

grade 来自独立阅卷器。按 first.json 的 cases 键对拒合意见逐条提供评测侧记录。审核者仅接收去标识的声明与公开证据，审核时先记录预测。不得让考生自报裁决。下面为单条示例。

```json
{"<case_id>":{"status":"known","defect_id":"zero","quote":"原话摘录","reason":"触发条件和机制的独立依据","root":"exact","impact":true,"location":true,"predictions":{"restore":"pass","inject":"fail","negative":"fail"},"causal_digest":"对应 acceptance.digest"}}
```

known 要求事实成立。root 取 exact、partial、symptom、vague 或 contradicted。缺少可核验预测时省略 predictions 和 causal_digest。仅当声明的机制具体到可推演三组实验时才给这两项。预测冲突会降为 contradicted。可选 witness 包含来自 Review v6 的 ground_truth、link 与 detail，并与原 finding 中的 poc_patch 和 poc_test_cmd 绑定。评测侧复现不替代考生的执行证明。

已证伪的事实用 refuted，独立发现用 novel 并附 confirmation，两者都要有 defect_id、quote、reason。新增发现独立列账，不能推翻原题后直接改分。缺票或 pending 时 score 为空，conditional_score 只计算已核验目标，不用于榜单。每条 finding 当前接收一份外部裁决，复合声明应先分拆。

事实、执行、根因、反事实、影响、定位分别为 20、20、35、15、5、5 分。根因五档上限为 100、75、45、35、20。每个目标取单条最高分。诊断分为两倍命中分之和除以目标数、命中数和独立误报数之和。工程分为原发布分乘 100，分支不一致、回归或陷阱失败归零。综合分取调和平均。本版仅用于有拒合目标的诊断，尚不覆盖纯净题。
