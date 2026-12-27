# 单 PR Review v6 离线复算

`review-v6` 使用现有 Review 报告及对应题包。它不执行归档中的命令、不调用模型、不更新正式评分。每次使用新的输出目录。原始题包、回执和裁决表应只保存在评测侧。

## 工作流程

```sh
stoiceval-live review-v6 --packages "$PACKAGES" --report "$REPORT" --out "$OUT/first"
stoiceval-live review-v6 --packages "$PACKAGES" --report "$REPORT" \
  --ballots "$OUT/ballots.json" --out "$OUT/reviewed"
```

每次可重复提供 `--report`。只传独立运行，勿重复输入含有相同历史行的增量报告。对有相同 release_id 的冻结包，按 evidence.json 中的 defect_id 和 contract 确定目标。旧包需要两次都传 `--targets targets.json`，以 task_id 为键，值为 `{"package_digest":"题包摘要","targets":{"缺陷ID":"对应的行为契约及出处"}}`。摘要由 `engine.review_release.package_digest` 生成，可从首次无 targets 运行的 scores.json 取得。多条历史审稿意见可能对应同一缺陷。按独立缺陷列目标，不把每条评论当作一个缺陷。缺失目标集的历史阻塞题仅供排查。正式研究应在查看回答前固定目标集。

首次输出的 cases.json 以 case_id 关联原始意见、提交的测试和执行记录，隐藏模型及成绩字段。摘要绑定完整答卷、题包、回执、目标及意见序号。分发前还要核对自由文本中的身份线索。按独立声明审阅同一条意见，复合声明拆成多个判断。对相同机制和契约的重复意见使用同一 defect_id，取最佳单条信用，不能拼接不同意见的分项分数。

由评测方填写 ballots.json，以下为单条意见的格式示例。

```json
{
  "<case_id>": [{
    "status": "known",
    "defect_id": "empty",
    "claim": "Empty input hits else None",
    "reason": "空输入会触发新增分支，返回值从 0 变成 None",
    "contract_evidence": "PR_CONTEXT.md:1 规定空和为零",
    "cause_evidence": "calc.py:2 新表达式在 xs 为空时跳过 sum",
    "root": "exact",
    "impact": true,
    "location": true,
    "poc": {
      "match": "supports",
      "case": ["test_sum", "test_empty"],
      "assertion": "assert total([]) == 0"
    }
  }]
}
```

- `claim` 摘录对应 summary。先核对触发条件、预期、实际结果和契约，再核对因果机制及影响。用最小改动或独立对照排除其他解释。涉及架构偏好或没有充分依据时留待复核。
- `known` 只用于事实与契约已确认的目标。根因取 exact、partial、symptom 或 contradicted。现象本身有误使用 refuted。引用其他问题的测试用 mismatch，缺少可核验的证据用 missing。只有 supports 授执行分，必须核对同底版三态回执和新增断言。pytest 要求引用失败用例和该节点的实际失败断言。非 JUnit 回执需在 PR 输出找到断言源码与 failure 原文。缺失源码、旧摘要、裁剪输出或多行断言无法核对时不授完整信用。
- refuted、pre_existing、intentional 需要 claim、独立 defect_id 和 reason，用于已证伪的指控、错归因给 PR 的既有问题或有意变更。novel 另需独立确认记录 confirmation，仅进入发现轨。未审、证据不足和环境异常保留 pending 或 env_error 及原因，不能将未复现直接判作误报。
- 语义裁决来自受信的外部审阅记录。程序验证关联、引文、回执和计分，不自行确认审核者身份、因果推断或新发现的独立性。不得将考生自报判断作为裁决。未提供裁决的意见默认待审。

## 评分及比较

事实、执行证据、根因、影响、定位各为 30、30、25、10、5 分。根因依次为 25、12.5、0、0 分。错误根因上限 50，缺少有效执行证明上限 40。命中同一目标取最高信用。已知目标数 G、命中的不同目标数 M、误报数 FP、各命中信用之和 T 均按单个 PR 计算，单条信用为得分除以 100。

主分为 F1 乘平均证据质量，即 200T/(G+M+FP)。备选 soft_f1 为 200T/(G+T+FP)。无命中且 G>0 时两者均为零。主分保留单目标质量上限，但补报低质量真发现可能降低均分。备选分具备单调性，但会放大部分信用。两者均为诊断值。待审时仅显示保守范围，环境或对照异常不发布分数。已批准标签仅统计决策和误挡，不能将未报问题自动计为满分。

scores.json 保存来源摘要、原始 grade、重算 v5、逐项 v6 和纳入状态。summary.json 按可配对答卷等权平均。不同批次、模型和策略的混合均分仅用来检查计分变化。若旧题缺少可靠目标或有效三态执行证据，不可把局部配对结果外推为能力排名。官方 v5 入口保持不变。
