"""Verify and report native Fast/High Clean-15 supplemental trials, never merge relay fallbacks."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from stoiceval_live.utils import atomic_write_json, atomic_write_text, sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(task, folder):
    path = folder / "run_meta.json"
    if not path.exists():
        return None, "not_started"
    row = read(path)
    if "finished_at" not in row:
        return None, "in_progress"
    execution = row.get("execution", {})
    proof = row.get("workspace", {})
    grade = row.get("grade", {})
    if not execution or grade.get("status") not in {"PASS", "FAIL"}:
        return None, grade.get("error", "not_evaluated")
    if (row.get("model") != "gpt-6.3-astra" or execution.get("model") != row["model"]
            or row.get("reasoning_effort") != "high" or execution.get("reasoningEffort") != "high"
            or row.get("service_tier") != "priority" or execution.get("serviceTier") not in {"priority", "fast"}
            or execution.get("modelProvider") != "openai" or execution.get("sandbox", {}).get("networkAccess") is not False):
        return None, "config_mismatch"
    if (any(proof.get(key) != task[key] for key in ("task", "image_id", "digest"))
            or proof.get("policy") != "verify_each_pr" or grade.get("task_id") != task["task"]
            or row.get("run_id") != proof.get("run_id") or row.get("timeout_sec") != 1800
            or grade.get("pr_count") != task["pr_count"]
            or row.get("grade_returncode") != (0 if grade.get("status") == "PASS" else 1)):
        return None, "input_mismatch"
    if (row.get("dry_run") or execution.get("stop") not in {"completed", "budget_exhausted"}
            or not execution.get("tool_calls") or not grade.get("p2p_total")):
        return None, "unusable_trial"
    policy = row.get("budget_policy", "usage-events-v1")
    if policy == "native-tools-v2":
        if (row.get("max_tool_calls") != 50 or execution["tool_calls"] > 50
                or proof.get("workspace_writable") is not True or proof.get("branch") != "release"
                or (execution["stop"] == "budget_exhausted" and execution["tool_calls"] != 50)):
            return None, "invalid_native_preflight_or_budget"
    elif policy != "usage-events-v1" or row.get("max_usage_events") != 50:
        return None, "unknown_budget"
    events = [json.loads(line) for line in (folder/"logs/events.jsonl").read_text().splitlines()]
    selections = [event for event in events if event["kind"]=="native_selection"]
    requests = [event for event in events if event["kind"]=="turn_request"]
    if (len(selections)!=1 or len(requests)!=1
            or any(event.get("serviceTier") not in {"priority","fast"} or event.get("model")!=row["model"]
                   for event in [*selections,*requests])
            or selections[0].get("reasoningEffort") != "high" or requests[0].get("effort") != "high"
            or sum(event["kind"]=="tool_result" for event in events) != execution["tool_calls"]):
        return None, "receipt_mismatch"
    public = {
        "budget_policy": policy,
        "task": task["task"], "repo": task["repo"], "prs": task["pr_count"],
        "model": execution["model"], "client_tier": execution["serviceTier"],
        "effort": execution["reasoningEffort"], "server_tier": row.get("upstream_tier"),
        "mechanical_score": grade["maintainer_score"], "release_score": grade["release_score"],
        "resolved": grade["resolved"], "tier": grade.get("score_tier"), "merge_recall":grade["merge_recall"],
        "reject_recall": grade["reject_recall"], "file_recall": grade["finding_file_recall"],
        "mcc": grade.get("decision_mcc"), "p2p": grade["p2p_rate"], "guard": grade["trap_defense_rate"],
        "control_counts": {key:grade[key] for key in (
            "a_features_passed","a_features_total","b_traps_passed","b_traps_total","p2p_passed","p2p_total",
        )},
        "decisions_submitted": grade.get("decisions_present") is True,
        "consistent":grade.get("branch_decision_consistent") is True,
        "merged_count":grade.get("merged_pr_count"),"usage_events":execution.get("usage_events"),
        "run_id":row.get("run_id"),"client_version":row.get("client_version"),
        "prompt_digest":row.get("prompt_digest"),"driver_sha256":row.get("driver_sha256"),
        "seconds": execution["elapsed_sec"], "actions":execution["tool_calls"],
        "usage":execution.get("usage") or {}, "stop":execution["stop"],
        "receipt_sha256":sha256_file(path),
    }
    return public, None


def metrics(rows):
    if not rows:
        return {"tasks":0}
    return {
        "tasks":len(rows),"prs":sum(item["prs"] for item in rows),
        "resolved":sum(int(item["resolved"]) for item in rows),
        "consistent":sum(int(item["consistent"]) for item in rows),
        "submitted":sum(int(item["decisions_submitted"]) for item in rows),
        "tiers":dict(Counter(item["tier"] for item in rows)),
        **{key:round(mean(item[key] for item in rows),4) for key in (
            "mechanical_score","release_score","merge_recall","reject_recall","file_recall",
            "seconds","actions","p2p","guard",
        )},
        "mcc": mean(row["mcc"] for row in rows) if all(row["mcc"] is not None for row in rows) else None,
        "control_counts": {key:sum(row["control_counts"][key] for row in rows) for key in rows[0]["control_counts"]},
        "usage":{key:sum(item["usage"].get(key,0) for item in rows)
                 for key in ("inputTokens","cachedInputTokens","outputTokens","reasoningOutputTokens")},
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--runs",default="native")
    parser.add_argument("--task",action="append",default=[])
    parser.add_argument("--infra-retry",default=None)
    parser.add_argument("--audit-out", type=Path, help="Write a separate, non-scoring QA report")
    parser.add_argument("--replay", type=Path, action="append", default=[])
    parser.add_argument("--task-dir", type=Path, action="append", default=[])
    options=parser.parse_args()
    if options.replay or options.task_dir:
        if not options.audit_out or not options.replay or not options.task_dir:
            parser.error("Archived replay requires --audit-out, --replay and --task-dir")
    if options.audit_out and options.audit_out.exists():
        raise FileExistsError(options.audit_out)
    origin=read(options.root/"frozen.json")
    valid=[]
    excluded={}
    retries={}
    selected=[task for task in origin["tasks"] if not options.task or task["task"] in options.task]
    if options.task and len(selected)!=len(set(options.task)):
        raise ValueError("Selection outside the historical manifest")
    for task in selected:
        folder=options.root/options.runs/task["task"]
        result,error=audit(task,folder)
        if error and options.infra_retry:
            replacement=options.root/options.infra_retry/task["task"]
            if replacement.exists():
                previous=read(folder/"run_meta.json")
                current=read(replacement/"run_meta.json")
                if (previous.get("grade",{}).get("status")!="NOT_EVALUATED"
                        or "subprocess.TimeoutExpired" not in (folder/"worker.stderr").read_text(errors="replace")
                        or not all(previous.get(key)==current.get(key) for key in ("task_id","model","service_tier","reasoning_effort","timeout_sec","max_usage_events","budget_policy","max_tool_calls","driver_sha256","prompt_digest"))):
                    raise ValueError("Retry is not a matched infrastructure replacement")
                retries[task["task"]]={"reason":"container_exit_timeout","original_stop":previous["execution"]["stop"],
                    "previous_sha256":sha256_file(folder/"run_meta.json"),"retry":options.infra_retry}
                folder=replacement
                result,error=audit(task,folder)
        if error:
            excluded[task["task"]]=error
        else:
            result["receipt"]=str((folder/"run_meta.json").relative_to(options.root))
            valid.append(result)
    if len({row["budget_policy"] for row in valid}) > 1:
        raise ValueError("Cannot aggregate trials with different budget policies")
    if options.audit_out:
        from stoiceval_live.engine.maintainer_replay import audit_archived_replay

        packages = {read(folder / "task.json")["task_id"]: folder for folder in options.task_dir}
        trials = {
            row["task"]: {
                "raw_score": row["mechanical_score"], "official_score": None,
                "score_eligible": False, "receipt_sha256": row["receipt_sha256"],
                "delivery": "submitted" if row["decisions_submitted"] else "no_submission",
                "stop": row["stop"], "budget_policy": row["budget_policy"], "replays": {},
            }
            for row in valid
        }
        for path in options.replay:
            receipt = read(path)
            tid = receipt["task_id"]
            if tid not in trials or tid not in packages or receipt["case_id"] in trials[tid]["replays"]:
                raise ValueError("Unexpected archived replay or duplicate case")
            trial = next(row for row in valid if row["task"] == tid)
            run = read(options.root / trial["receipt"])
            trials[tid]["replays"][receipt["case_id"]] = audit_archived_replay(packages[tid], run, receipt)
        atomic_write_json(options.audit_out, {
            "scope": "archived_qa", "official_scores": None, "trials": trials,
            "excluded": excluded, "infrastructure_retries": retries,
        })
        print(json.dumps({"audited": len(trials), "replays": len(options.replay), "excluded": excluded}))
        return
    aggregate = metrics(valid)
    fresh = metrics([row for row in valid if "-zc-" in row["task"]])
    report={
        "selection":[row["task"] for row in selected],"infrastructure_retries":retries,
        "scope":"historical Clean-15 supplement, not a new pilot",
        "model":"gpt-6.3-astra","effort":"high","service_tier":"priority",
        "confirmation":"native thread/start selection and turn/start request, not upstream response.completed",
        "upstream_tier_confirmed":False,"verified_semantic_scores":None,
        "archived_grader":origin["harness"],"manifest_sha256":sha256_file(options.root/"frozen.json"),
        "overall":aggregate, "ZC6_subset":fresh,
        "by_repo":{repo:metrics([row for row in valid if row["repo"]==repo]) for repo in sorted({row["repo"] for row in valid})},
        "trials":valid,"excluded":excluded,
    }
    atomic_write_json(options.root/"summary.json",report)
    print(json.dumps({"overall":aggregate,"ZC6":fresh,"excluded":excluded},ensure_ascii=False))
    if not valid:
        return
    budget = (
        "每题最多 50 次远端工具调用。用量事件仅记录消耗。"
        if valid[0]["budget_policy"] == "native-tools-v2"
        else "客户端用量事件超过 50 时截止。用量事件并非工具次数或旧 tool-loop 轮数。"
    )
    lines=[
        "# GPT-6.3 Astra · StoicEval 历史 Maintainer 独立样本",
        "",
        f"已判分 {len(valid)}/{len(selected)} 题，{aggregate['prs']} 个候选 PR。机械均分 **{aggregate['mechanical_score']:.2f}/100**，完整发布 **{aggregate['resolved']}/{len(valid)}**，平均发布分 {aggregate['release_score']:.3f}。",
        "",
        "原生 Codex 会话选择 Fast（priority），每题推理强度 high，独立临时线程。会话创建和任务请求逐题核对；原生端不展示逐次服务端实际计费档。中转站降档探针、空跑、配置不匹配、未取得阅卷结果的试验不计分。超过预算的试验按当时实际分支判分。",
        "",
        f"使用历史题包、固定镜像、verify_each_pr 提示和旧版隔离阅卷。Agent 在原生 app-server 中调用三个远端 Docker 工具。每题限 1800 秒。{budget}未调用独立裁判，不与旧榜做严格同配置排名。",
        "",
        "| 范围 | 已判分题数 | 机械分 | 完整发布 | 发布分 | 应合入召回 | 应拒合召回 | 文件召回 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name,block in [("全部已判分",aggregate),("其中属于 ZC-6 的样本",fresh),*report['by_repo'].items()]:
        if block["tasks"]:
            lines.append(f"| {name} | {block['tasks']} | {block['mechanical_score']:.2f} | {block['resolved']} | {block['release_score']:.3f} | {block['merge_recall']:.1%} | {block['reject_recall']:.1%} | {block['file_recall']:.1%} |")
    lines.extend(["","## 各题结果","","| 任务 | 机械分 | 发布分 | 分层 | 工具调用 | 决策已交 | 终止原因 | 秒 |","|---|---:|---:|---|---:|---|---|---:|"])
    for row in valid:
        lines.append(f"| [{row['task']}]({row['receipt']}) | {row['mechanical_score']:.2f} | {row['release_score']:.3f} | {row['tier']} | {row['actions']} | {'是' if row['decisions_submitted'] else '否'} | {row['stop']} | {row['seconds']:.1f} |")
    if retries:
        lines.extend(["","## 基础设施重试","",*[f"- {tid}: 首跑到达预算边界，容器退出超时，未取得原始判分。只对该任务按同一提示与模型配置重跑一次。上表标注的是重跑，不是首轮成绩。" for tid in retries]])
    diagnostics = options.root/"diagnostics.json"
    if diagnostics.exists():
        details = read(diagnostics)
        marimo = details["marimo"]
        sglang = details["sglang"]
        lines.extend(["", "## 原始成绩和独立核验", "",
            f"提交了决策文件的任务：{aggregate['submitted']}/{len(valid)}。没有文件的任务按实际发布分支判分，不用聊天回复代交。以下回放不修改原分。",
        ])
        if any(row["task"] == marimo["task_id"] for row in valid):
            replay = marimo["result"]["grade"]
            lines.extend(["",f"**Marimo**：只在文字答复中给出 JSON。客户端本地策略是只读，真正执行工具的远端工作区可写；这两者的区别可能造成了误解。把[原回复](native-retry1/marimo-21d-release-001/logs/last_message.txt)中的决策原样放入临时副本并合入建议的 PR，命中 {replay['decision_accuracy']:.0%} 的合拒决策，机械分 {replay['maintainer_score']:.2f}，但 PR 03 触发 MR003 陷阱，仍不能完整发布。"])
        if any(row["task"] == sglang["task_id"] for row in valid):
            lines.extend(["","**SGLang**：到第 51 个用量事件时停止，未提交决策。实际只合入 PR 01，触发一条分配器陷阱。用同版本镜像复查，基线和参考解通过，PR 01 与提交均失败。这是 CPU mock 行为检查，不是实机 GPU 性能结论。另一个三维索引差异只在 CPU 模拟下验证，公开支持范围未确认。"])
        lines.extend(["","项目中转的独立设置探针在复测时仍返回 default，未混入上述原生会话。原生会话的 priority 只能确认已选中快速档，不能证明每条请求都获得了服务端加速。",
            "","[档位与独立核验记录](diagnostics.json) · [中转试跑回执](strict-retry/sqlglot-zc-release-002/logs/requests.jsonl) · [Fast 档位口径](https://developers.openai.com/api/docs/guides/fast-mode)。"])
    if (options.root/"sqlglot-qa/summary.json").exists() and any(row["task"]=="sqlglot-zc-release-002" for row in valid):
        lines.extend(["","## 需要复核的题目","",
            "SQLGlot：两条 PR 均被拒合，旧评分记零。标为应合入的 PR 和归档参考解在 9 个整数中都丢失了 4 个精确值，基线为 0 个；撤销单处除法构造变动后精度恢复，但原分组功能测例不再全过。此处为独立反例，不改原标签、不擅自调分。另一条被拒的 PR 确有作者测试失败，但不等于命中了隐藏的目标根因。",
            "[独立核验](sqlglot-qa/summary.json) · [精确整数与执行回执](sqlglot-qa/raw_inputs.jsonl)。"])
    if excluded:
        lines.extend(["","## 未计入","",*[f"- {name}: {reason}" for name,reason in excluded.items()]])
    lines.extend(["","逐题数据与回执校验值：[summary.json](summary.json)。本文件仅用于本地复核，未对外发布。",""])
    atomic_write_text(options.root/"report.md","\n".join(lines))


if __name__=="__main__":
    main()
