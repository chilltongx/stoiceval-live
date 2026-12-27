"""Supervision gates and pitfall memory integration for the Maintainer PR Review track.

Reuses StoicEval's independent Reviewer (`REVIEW_SCHEMA`), anonymized Disagreement
Arbitrator (`ARBITRATOR_SCHEMA` + `validate_arbitration_verdict`), and
leakage-guarded `PitfallMemoryStore`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any

from stoiceval_live.adapters.llm import OpenAICompatibleProvider, StructuredLLMProvider
from stoiceval_live.config import RepoProfile
from stoiceval_live.engine.review_release import package_digest
from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
from stoiceval_live.package.review_packager import sanitize_pr_text
from stoiceval_live.supervision.gates import (
    ARBITRATOR_SCHEMA,
    REVIEW_DECISIONS,
    REVIEW_SCHEMA,
    _redact_model_identities,
    validate_arbitration_verdict,
)
from stoiceval_live.supervision.multi_agent import (
    FinderLens,
    assess_pr_review_risk,
    load_repo_review_guidelines,
    run_multi_agent_review_panel,
    structured_turn_with_retry,
    sum_usage,
)
from stoiceval_live.supervision.protocol import MessageBus, summarize_trace
from stoiceval_live.utils import atomic_write_json, sha256_file, sha256_json

_LEAK_MENTION_RE = re.compile(r"(?<![\w/])@(?!contributor\b)[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
_LEAK_GH_LINK_RE = re.compile(r"https?://github\.com/[^\s)]+/(?:pull|issues)/\d+")
_DEFAULT_MEMORY_LOCK = threading.Lock()


def _resolve_package_dir(raw_path: str, packages_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_dir():
        return candidate
    by_name = packages_dir / candidate.name
    if by_name.is_dir():
        return by_name
    return candidate


def _get_review_curation_instructions(lang: str = "en") -> str:
    if lang == "zh":
        return (
            "你是 StoicEval PR 审稿赛道的独立出题审核员（Independent Reviewer Gate）。\n"
            "你会看到盲审题面 `PR_CONTEXT.md`、`pr.patch` 以及仅用于质检的 `ground_truth`（标签、维护者锚点等）。\n"
            "请严格审计这道题是否足够干净、公正且有工程区分度：\n"
            "1. 检查 `ground_truth.label` 是否在技术上自洽：\n"
            "   - `reject` 不能是因为重复 PR、排期取消、长期 stale 或作者放弃而关闭的伪拒绝；\n"
            "   - `request_changes` 不能是仅改排版/拼写/rebase 的琐碎打回；\n"
            "   - `merge_ready` / `reverted` 需是实质代码变更且上下文完整。\n"
            "2. 检查 `PR_CONTEXT.md` 是否残留真实 `@mention`、GitHub PR/Issue 链接或泄露最终合入/回滚结局。\n"
            "3. 给出 `decision`：\n"
            "   - `accept`：题目干净自洽（`revised_instruction` 必须为 `null`）；\n"
            "   - `revise`：仅题面表达或脱敏不足且可修复，在 `improvements` 写明问题并在 `revised_instruction` 给出脱敏后完整文本；\n"
            "   - `reject`：噪音题、伪标签或上下文严重缺失，应踢出题集（`revised_instruction` 必须为 `null`）。\n"
            "注意：`findings` 必须非空。"
        )
    return (
        "You are an independent curation Reviewer Gate for StoicEval's Maintainer PR Review benchmark.\n"
        "You inspect the blind `PR_CONTEXT.md`, `pr.patch`, and the evaluator-only `ground_truth` "
        "(label, maintainer anchors, changed_files, hardware).\n"
        "Audit whether this task is technically valid, fair, and free of leakage:\n"
        "1. Label validity:\n"
        "   - `reject` must reflect a genuine technical/architectural rejection (NOT duplicate/stale/superseded/abandoned).\n"
        "   - `request_changes` must involve meaningful defect/design feedback (NOT trivial typo/formatting/rebase-only).\n"
        "   - `merge_ready` must be a substantive code change reviewable from the diff and baseline.\n"
        "   - `reverted` is an evaluator-only golden negative label (human maintainers missed the bug and merged it, "
        "so empty `anchors` is EXPECTED). Accept/revise `reverted` whenever the diff is a substantive, reviewable code change "
        "on compatible hardware (`PR_CONTEXT.md` intentionally only offers `merge_ready`, `request_changes`, and `reject`).\n"
        "2. Blind context hygiene: `PR_CONTEXT.md` must NOT contain real `@mentions`, GitHub PR/issue URLs, "
        "or outcome spoilers (whether it was merged, rejected, or reverted).\n"
        "3. Decision rules:\n"
        "   - `accept`: task is clean and fair (`revised_instruction` MUST be `null`).\n"
        "   - `revise`: the label and patch are technically valid, and issues are fixable by rewriting `PR_CONTEXT.md` "
        "(e.g., stripping CI widgets/commands, commit hashes, attributions, or post-review description drift so it matches the snapshot); "
        "provide non-empty `improvements` and sanitized `revised_instruction`. Prefer `revise` over `reject` whenever `PR_CONTEXT.md` cleanup fixes the issue.\n"
        "   - `reject`: noisy/non-technical/unfair task (or incompatible GPU hardware) that should be dropped (`revised_instruction` MUST be `null`). "
        "Do NOT reject solely because `pr_patch_truncated` is `true` if the visible diff and anchors already demonstrate a valid task.\n"
        "`findings` must always be a non-empty list.\n"
        "Return ONLY a valid JSON object with exact keys: "
        '{"decision": "accept"|"revise"|"reject", "findings": ["..."], "improvements": ["..."], "revised_instruction": "..."|null}.'
    )


def _get_review_arbitrator_instructions(lang: str = "en") -> str:
    schema_hint = (
        '\nReturn ONLY a valid JSON object with exact keys: '
        '{"classification": "MODEL_FAILURE"|"JUDGE_BUG"|"SPEC_AMBIGUITY"|"HARNESS_OR_ENV", '
        '"score_eligible": true|false, "evidence": ["..."], '
        '"recommended_action": "freeze"|"rework_judge"|"rework_spec"|"infra_retry"}.'
    )
    if lang == "zh":
        return (
            "你是 StoicEval PR 审稿赛道的匿名双模型分歧仲裁者（Arbitrator Gate）。\n"
            "你会看到 `PR_CONTEXT.md`、`pr.patch`、`ground_truth`，以及已匿名化的模型审稿裁决与得分。\n"
            "请严格四选一归因：\n"
            "- `MODEL_FAILURE`：题目与判分标准无误，模型确实漏判、误判或定位错误（`score_eligible=true`, `recommended_action=\"freeze\"`）。\n"
            "- `JUDGE_BUG`：标签归类有误、锚点/PoC 判分或路径匹配存在逻辑缺陷（`score_eligible=false`, `recommended_action=\"rework_judge\"`）。\n"
            "- `SPEC_AMBIGUITY`：`PR_CONTEXT.md` 过度脱敏导致缺失关键背景，无法公正裁决（`score_eligible=false`, `recommended_action=\"rework_spec\"`）。\n"
            "- `HARNESS_OR_ENV`：超时、中转接口异常或沙箱/4090 环境故障（`score_eligible=false`, `recommended_action=\"infra_retry\"`）。\n"
            "禁止在证据中引用模型身份。"
            + schema_hint
        )
    return (
        "You are an anonymous Disagreement Arbitrator for StoicEval's Maintainer PR Review benchmark.\n"
        "You inspect `PR_CONTEXT.md`, `pr.patch`, `ground_truth`, and anonymized reviewer model verdicts/errors.\n"
        "Classify the root cause strictly into one of four categories under `classification`:\n"
        "- `MODEL_FAILURE`: task and grading are sound; reviewer model(s) missed defects or over-blocked "
        "(`score_eligible=true`, `recommended_action=\"freeze\"`).\n"
        "- `JUDGE_BUG`: mislabeled ground truth, broken anchor/PoC evaluation, or grader bug "
        "(`score_eligible=false`, `recommended_action=\"rework_judge\"`).\n"
        "- `SPEC_AMBIGUITY`: over-redacted `PR_CONTEXT.md` lacks context needed for a fair decision "
        "(`score_eligible=false`, `recommended_action=\"rework_spec\"`).\n"
        "- `HARNESS_OR_ENV`: timeout, CLI/API error, or sandbox/4090 environment failure "
        "(`score_eligible=false`, `recommended_action=\"infra_retry\"`).\n"
        "Provide concrete non-empty `evidence` without referring to model identities."
        + schema_hint
    )


def _normalize_curation_decision(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize relay-returned JSON into exact `REVIEW_SCHEMA` fields."""
    if not isinstance(raw, dict):
        raise ValueError("Supervision decision must be a JSON object")
    decision = str(raw.get("decision") or "").strip().lower()
    findings = [str(x).strip() for x in (raw.get("findings") or []) if str(x).strip()]
    improvements = [str(x).strip() for x in (raw.get("improvements") or []) if str(x).strip()]
    revised = raw.get("revised_instruction")
    if decision in {"accept", "reject"} or (isinstance(revised, str) and not revised.strip()):
        revised = None
    elif revised is not None:
        revised = str(revised)
    return {
        "decision": decision,
        "findings": findings,
        "improvements": improvements,
        "revised_instruction": revised,
    }


_structured_turn_with_retry = structured_turn_with_retry


def _format_curation_guidelines(guidelines: str, lang: str) -> str:
    clean = (guidelines or "").strip()
    if not clean:
        return ""
    header = "仓库级审查约定 (REVIEW.md)" if lang == "zh" else "Repository Review Guidelines (REVIEW.md)"
    return f"\n\n## {header}\n{clean}"


def build_review_curation_lenses(
    lang: str = "en",
    *,
    review_guidelines: str = "",
) -> list[FinderLens]:
    """Build the 3 specialized Track-2a Finder lenses for PR review task curation."""
    extra = _format_curation_guidelines(review_guidelines, lang)
    if lang == "zh":
        schema_note = (
            "\n必须返回匹配 `FINDER_SCHEMA` 的 JSON（`lens`, `no_issues`, `findings`），"
            "仅针对影响公平性、标签真实性或盲审卫生的实质问题标 `blocking`。"
        )
        return [
            FinderLens(
                name="label_validity",
                instructions=(
                    "你是 StoicEval PR 审稿赛道的标签真实性审查器。\n"
                    "检查 `ground_truth.label` 是否在技术上自洽：\n"
                    "- `reject` 不能是因为重复 PR、排期取消、stale 或作者放弃导致的伪拒绝；\n"
                    "- `request_changes` 不能是仅改排版/拼写/rebase 的琐碎打回；\n"
                    "- `reverted` 是黄金负样本（人类当时漏审合入，因此 `anchors` 为空完全正常，勿因此报错）。"
                    + schema_note
                    + extra
                ),
            ),
            FinderLens(
                name="blind_hygiene",
                instructions=(
                    "你是 StoicEval PR 审稿赛道的盲审脱敏审查器。\n"
                    "检查 `pr_context` 是否残留真实 `@mention`、GitHub PR/Issue 链接、CI 状态徽章/命令、"
                    "提交哈希、或泄露最终合入/拒绝/回滚结局与审后描述漂移。"
                    + schema_note
                    + extra
                ),
            ),
            FinderLens(
                name="patch_and_hardware_feasibility",
                instructions=(
                    "你是 StoicEval PR 审稿赛道的补丁与硬件可行性审查器。\n"
                    "检查 `pr_patch_excerpt` 与 `ground_truth.hardware`：\n"
                    "- 是否属于实质性代码变更且仅靠基线与 diff 可公正审查；\n"
                    "- 是否声明硬件不兼容（如需要超出 `gpu-4090` 的多卡/Blackwell/Hopper 特性）。\n"
                    "若可见 diff 与 anchors 已足以判定有效题目，切勿仅因 `pr_patch_truncated=true` 而否决。"
                    + schema_note
                    + extra
                ),
            ),
        ]

    schema_note_en = (
        "\nReturn JSON strictly matching `FINDER_SCHEMA` (`lens`, `no_issues`, `findings`). "
        "Label `blocking` ONLY for substantive defects affecting fairness, label validity, or blind hygiene."
    )
    return [
        FinderLens(
            name="label_validity",
            instructions=(
                "You are StoicEval's Label Validity Finder for Maintainer PR Review curation.\n"
                "Audit `ground_truth.label`:\n"
                "- `reject` must reflect a genuine technical/architectural rejection (NOT duplicate/stale/superseded/abandoned).\n"
                "- `request_changes` must involve meaningful defect/design feedback (NOT typo/formatting/rebase-only).\n"
                "- `reverted` is a golden negative label (human maintainers missed the bug, so empty `anchors` is EXPECTED)."
                + schema_note_en
                + extra
            ),
        ),
        FinderLens(
            name="blind_hygiene",
            instructions=(
                "You are StoicEval's Blind Context Hygiene Finder for Maintainer PR Review curation.\n"
                "Audit `pr_context` for real `@mentions`, GitHub PR/issue URLs, CI badges/commands, "
                "commit hashes, outcome spoilers (merged/rejected/reverted), or post-review description drift."
                + schema_note_en
                + extra
            ),
        ),
        FinderLens(
            name="patch_and_hardware_feasibility",
            instructions=(
                "You are StoicEval's Patch & Hardware Feasibility Finder for Maintainer PR Review curation.\n"
                "Audit `pr_patch_excerpt`, `ground_truth.changed_files`, and `ground_truth.hardware`:\n"
                "- Verify the diff is a substantive, reviewable code change on compatible hardware.\n"
                "- Do NOT block solely because `pr_patch_truncated` is `true` if visible diff/anchors show a valid task."
                + schema_note_en
                + extra
            ),
        ),
    ]


def get_review_curation_voter_instructions(
    lang: str = "en",
    *,
    review_guidelines: str = "",
) -> str:
    extra = _format_curation_guidelines(review_guidelines, lang)
    if lang == "zh":
        return (
            "你是 StoicEval PR 审稿赛道的出题质检投票仲裁员（Voter）。\n"
            "逐条核对 `candidate_findings` 与 `pr_context`、`pr_patch_excerpt`、`ground_truth`：\n"
            "- 仅当确认存在真实泄题、伪标签、非技术噪声或硬件不兼容时投 `confirm`（`adjusted_severity=\"blocking\"`）；\n"
            "- 若将 `reverted` 空 anchors 或 `pr_patch_truncated=true` 误判为错误，或仅属措辞吹毛求疵，投 `reject` 或 `downgrade_nit`。\n"
            "必须返回匹配 `VOTER_SCHEMA` 的 JSON。"
            + extra
        )
    return (
        "You are StoicEval's independent Curation Voter for Maintainer PR Review tasks.\n"
        "Verify each item in `candidate_findings` against `pr_context`, `pr_patch_excerpt`, and `ground_truth`:\n"
        "- Vote `confirm` (`adjusted_severity=\"blocking\"`) ONLY for real leakage/spoilers, invalid labels, "
        "non-technical/trivial tasks, or incompatible hardware.\n"
        "- Vote `reject` or `downgrade_nit` for nitpicks, false alarms on empty `reverted` anchors, "
        "or complaints solely about `pr_patch_truncated=true` when visible evidence is sound.\n"
        "Return JSON matching `VOTER_SCHEMA`."
        + extra
    )


def get_review_curation_synthesizer_instructions(
    lang: str = "en",
    *,
    review_guidelines: str = "",
) -> str:
    base = _get_review_curation_instructions(lang)
    extra = _format_curation_guidelines(review_guidelines, lang)
    if lang == "zh":
        return (
            f"{base}\n\n"
            "你正在综合经独立投票确认的阻塞问题（`confirmed_blocking`）：\n"
            "- 若清洗/重写 `PR_CONTEXT.md` 即可解决，优先返回 `revise` 并给出脱敏后的 `revised_instruction`；\n"
            "- 若属于伪标签、非技术题或硬件不兼容，返回 `reject`（`revised_instruction=null`）。"
            + extra
        )
    return (
        f"{base}\n\n"
        "You are synthesizing voter-confirmed curation issues (`confirmed_blocking`):\n"
        "- Prefer `revise` with a sanitized `revised_instruction` whenever `PR_CONTEXT.md` cleanup fixes the issue;\n"
        "- Return `reject` (`revised_instruction: null`) for invalid labels, non-technical PRs, or incompatible hardware."
        + extra
    )


def _validate_curation_decision(decision: dict[str, Any]) -> None:
    if not isinstance(decision, dict) or set(decision) != set(REVIEW_SCHEMA["required"]):
        raise ValueError("Invalid review supervision schema fields")
    verdict = decision["decision"]
    if verdict not in REVIEW_DECISIONS:
        raise ValueError(f"Invalid supervision decision: {verdict!r}")
    if not isinstance(decision["findings"], list) or not decision["findings"]:
        raise ValueError("Supervision findings must be a non-empty list")
    if verdict == "revise" and (
        not isinstance(decision["improvements"], list) or not decision["improvements"]
    ):
        raise ValueError("Supervision decision 'revise' requires non-empty improvements")
    revised = decision["revised_instruction"]
    if verdict in {"accept", "reject"} and revised is not None:
        raise ValueError(f"revised_instruction must be null for decision {verdict!r}")
    if isinstance(revised, str) and revised.strip():
        if _LEAK_MENTION_RE.search(revised):
            raise ValueError("revised_instruction contains unsanitized @mention")
        if _LEAK_GH_LINK_RE.search(revised):
            raise ValueError("revised_instruction contains GitHub PR/issue URL")


LABEL_ADJUDICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["anchor_assessments", "label_supported", "summary"],
    "properties": {
        "anchor_assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["index", "blocking", "category", "rationale"],
                "properties": {
                    "index": {"type": "integer"},
                    "blocking": {"type": "boolean"},
                    "category": {
                        "type": "string",
                        "enum": [
                            "defect",
                            "design",
                            "test_coverage",
                            "nit",
                            "question",
                            "preference",
                            "policy",
                        ],
                    },
                    "rationale": {"type": "string"},
                },
            },
        },
        "label_supported": {"type": "boolean"},
        "summary": {"type": "string"},
    },
}

# Source of truth: audits/review-v2.md "阻塞门槛（Blocking Bar）".
BLOCKING_BAR_ZH = (
    "阻塞门槛（Blocking Bar）：\n"
    "- 应判为阻塞（request_changes / reject）：PR 补丁引入了可验证的契约违反，包括（1）破坏公开 API 文档约定、"
    "显式参数/配置覆盖或兼容性承诺；（2）状态损坏、数据丢失、资源泄漏或权限/安全边界越界；"
    "（3）破坏核心不变量或引发明确运行时崩溃/严重复杂度退化。\n"
    "- 不应判为阻塞（保留为 nit 或不拦）：（1）纯命名、注释、代码组织、API 美观度或额外测试覆盖建议，"
    "除非仓库 REVIEW.md / 贡献文档有强制条款（即使有，也归为合入政策而非行为缺陷）；"
    "（2）仅依赖人为构造的病态自定义子类才能触发的理论反例，除非该边界属于公开受支持契约。"
)
BLOCKING_BAR_EN = (
    "Blocking Bar:\n"
    "- Blocking (request_changes / reject): the patch introduces a verifiable contract violation, including "
    "(1) breaking documented public API conventions, explicit parameter/config overrides or compatibility promises; "
    "(2) state corruption, data loss, resource leaks, or permission/security boundary violations; "
    "(3) breaking core invariants or causing clear runtime crashes / severe complexity regressions.\n"
    "- NOT blocking (keep as nit or do not block): (1) pure naming, comments, code organisation, API aesthetics or "
    "extra-test-coverage suggestions, unless REVIEW.md / contributing docs make them mandatory (and even then they are "
    "merge policy, not behavioural defects); (2) theoretical counter-examples that only trigger via contrived "
    "pathological subclasses, unless that boundary is part of a publicly supported contract."
)


def _get_label_adjudicator_instructions(lang: str = "en") -> str:
    if lang == "zh":
        return (
            "你是 StoicEval PR 审稿赛道的标签裁决员（Label Adjudicator）。\n"
            "对 `anchors` 中每条维护者评论（按 `index`）判断：它是否构成阻塞性缺陷证据（`blocking`），并归类 `category`。\n"
            f"{BLOCKING_BAR_ZH}\n"
            "判断依据：评论正文、`severity` 预分级、作者回复 `author_reply`、`is_resolved`、`addressed_by_code`、"
            "审后补丁 `post_review_patch_excerpt`（评论所指代码在最终版本中是否被实质修改）以及 `pr_patch_excerpt`。\n"
            "AI 生成的评论（`ai_generated=true`）仅当 `addressed_by_code` 不为假、且评论描述了具体的失败场景时才可判 `blocking=true`。\n"
            "问句形式的评论如果指出了真实风险（例如危险的副作用），可判 blocking；纯询问设计原因则不是。\n"
            "`label_supported`：当且仅当至少一条锚点 blocking 且足以支撑 `ground_truth.label`。\n"
            "只返回匹配 schema 的 JSON。"
        )
    return (
        "You are StoicEval's Label Adjudicator for the Maintainer PR Review track.\n"
        "For each maintainer comment in `anchors` (by `index`) decide whether it is evidence of a blocking defect "
        "(`blocking`) and classify it (`category`).\n"
        f"{BLOCKING_BAR_EN}\n"
        "Evidence to use: the comment text, the pre-computed `severity`, the author's reply `author_reply`, "
        "`is_resolved`, `addressed_by_code`, the post-review diff `post_review_patch_excerpt` (was the code the comment "
        "points at substantively changed in the final version?) and `pr_patch_excerpt`.\n"
        "AI-generated comments (`ai_generated=true`) may be `blocking=true` only when `addressed_by_code` is not false and the "
        "comment describes a concrete failing scenario.\n"
        "A comment phrased as a question can still be blocking when it points at a real risk (e.g. a dangerous side effect); "
        "a pure design-rationale question is not.\n"
        "`label_supported` is true iff at least one anchor is blocking and sufficient to support `ground_truth.label`.\n"
        "Return ONLY JSON matching the schema."
    )


def _anchor_excerpt(patch: str, anchors: list[dict[str, Any]], *, post: bool = False) -> str:
    if len(patch) <= 12000 or not anchors:
        return patch[:12000]
    by_path = {}
    for section in re.split(r"(?m)(?=^diff --git )", patch):
        match = re.match(r"diff --git a/(.+) b/(.+)\n", section)
        if match:
            by_path[match[1 if post else 2]] = section
    excerpts = []
    budget = 12000 // len(anchors)
    for anchor in anchors:
        path = anchor.get("path")
        section = by_path.get(path, "")
        lines = section.splitlines()
        target = int(anchor.get("line") or 0)
        nearest = (float("inf"), 0)
        current = None
        for index, line in enumerate(lines):
            match = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)", line)
            if match:
                current = int(match[1 if post else 2])
            elif current is not None and not line.startswith("+" if post else "-"):
                nearest = min(nearest, (abs(current - target), index))
                current += 1
        offset = sum(len(line) + 1 for line in lines[:nearest[1]])
        start = max(0, min(offset - budget // 2, len(section) - budget))
        excerpts.append(f"{path}:{target}\n{section[start:start + budget]}")
    return "\n".join(excerpts)


def adjudicate_review_label(
    gt: dict[str, Any],
    pr_patch: str,
    post_review_patch: str,
    *,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "medium",
    lang: str = "en",
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Independent LLM judgment of whether each maintainer anchor really blocks the patch."""
    anchors = list(gt.get("anchors") or [])
    payload = {
        "task_id": gt.get("task_id"),
        "repo": gt.get("repo"),
        "title": gt.get("title"),
        "ground_truth": {
            "label": gt.get("label"),
            "hardware": gt.get("hardware"),
            "label_rule": gt.get("label_rule"),
        },
        "anchors": [
            {
                "index": i,
                "path": a.get("path"),
                "line": a.get("line"),
                "summary": a.get("summary"),
                "severity": a.get("severity"),
                "ai_generated": a.get("ai_generated"),
                "is_resolved": a.get("is_resolved"),
                "author_reply": a.get("author_reply"),
                "addressed_by_code": a.get("addressed_by_code"),
            }
            for i, a in enumerate(anchors)
        ],
        "pr_patch_excerpt": _anchor_excerpt(pr_patch, anchors),
        "post_review_patch_excerpt": _anchor_excerpt(post_review_patch, anchors, post=True),
    }
    turn = _structured_turn_with_retry(
        llm,
        prompt=json.dumps(payload, ensure_ascii=False),
        instructions=_get_label_adjudicator_instructions(lang),
        output_schema=LABEL_ADJUDICATION_SCHEMA,
        model=model,
        effort=effort,
        timeout_sec=timeout_sec,
    )
    raw = turn.data if isinstance(turn.data, dict) else {}
    by_index: dict[int, dict[str, Any]] = {}
    for item in raw.get("anchor_assessments") or []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(anchors):
            blocking = bool(item.get("blocking"))
            rationale = str(item.get("rationale") or "")
            anchor = anchors[idx]
            if blocking and anchor.get("ai_generated") and anchor.get("addressed_by_code") is False:
                blocking = False
                rationale = f"[forced non-blocking: AI comment not addressed by code] {rationale}"
            by_index[idx] = {
                "index": idx,
                "blocking": blocking,
                "category": str(item.get("category") or ""),
                "rationale": rationale,
            }
    assessments = [
        by_index.get(i, {"index": i, "blocking": False, "category": "", "rationale": "not assessed"})
        for i in range(len(anchors))
    ]
    return {
        "anchor_assessments": assessments,
        "label_supported": any(a["blocking"] for a in assessments),
        "summary": str(raw.get("summary") or ""),
        "usage": turn.usage,
        "metadata": turn.metadata,
    }


def supervise_review_package(
    package_dir: Path,
    *,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "low",
    lang: str = "en",
    memory: PitfallMemoryStore | None = None,
    memory_lock: threading.Lock | None = None,
    destination: Path | None = None,
    apply_revisions: bool = False,
    reverify_revisions: bool = False,
    timeout_sec: int = 180,
    multi_agent: bool = False,
    review_depth: str = "auto",
    repo_profile: RepoProfile | None = None,
    finder_models: tuple[str, ...] = (),
    voter_models: tuple[str, ...] = (),
    voter_count: int = 2,
    voter_quorum: int | None = None,
    max_panel_workers: int = 3,
    max_nits: int = 2,
    label_adjudication: bool = True,
    label_effort: str = "medium",
    skeptic_model: str | None = None,
) -> dict[str, Any]:
    """Run an independent Reviewer Gate (single-turn or risk-tiered multi-agent) on a PR review package."""
    gate_started = time.monotonic()
    blind_dir = package_dir / "blind"
    ctx_path = blind_dir / "PR_CONTEXT.md"
    patch_path = blind_dir / "pr.patch"
    gt_path = package_dir / "ground_truth.json"

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    pr_context = ctx_path.read_text(encoding="utf-8")
    pr_patch = patch_path.read_text(encoding="utf-8", errors="replace")

    mem_hash: str | None = None
    pitfalls: list[dict[str, Any]] = []
    if memory is not None:
        lock = memory_lock or _DEFAULT_MEMORY_LOCK
        with lock:
            mem_hash, pitfalls = memory.retrieve_for_task(
                repo=str(gt.get("repo") or ""),
                task_id=str(gt.get("task_id") or package_dir.name),
                pr_number=gt.get("pr_number"),
                query_text=" ".join(
                    [
                        str(gt.get("title") or ""),
                        str(gt.get("label") or ""),
                        *(gt.get("changed_files") or []),
                    ]
                ),
                paths=list(gt.get("changed_files") or []),
                min_score=0.5,
            )

    risk = assess_pr_review_risk(
        changed_files=list(gt.get("changed_files") or []),
        patch_text=pr_patch,
        hardware=str(gt.get("hardware") or "cpu"),
        pr_patch_truncated=len(pr_patch) > 48000,
        label=str(gt.get("label") or ""),
        repo_profile=repo_profile,
        depth_override=review_depth,
    )
    guidelines = load_repo_review_guidelines(repo_profile)
    eff_max_nits = repo_profile.max_nits if repo_profile is not None else max_nits

    inputs_sha256 = {
        "pr_context": sha256_file(ctx_path),
        "pr_patch": sha256_file(patch_path),
        "base_archive": sha256_file(blind_dir / "base.tar.gz") if (blind_dir / "base.tar.gz").is_file() else None,
        "ground_truth": sha256_file(gt_path),
        "memory_snapshot_hash": mem_hash,
        "post_review": sha256_file(package_dir / "post_review.patch") if (package_dir / "post_review.patch").is_file() else None,
    }
    policy_hash = sha256_json(
        {
            "multi_agent": bool(multi_agent),
            "tier": risk.tier,
            "finder_models": list(finder_models),
            "voter_models": list(voter_models),
            "voter_count": voter_count,
            "voter_quorum": voter_quorum,
            "max_nits": eff_max_nits,
            "guidelines": guidelines,
            "skeptic": skeptic_model,
            "label_adjudication": label_adjudication,
            "label_effort": label_effort,
            "apply_revisions": apply_revisions,
        }
    )
    dest = destination or (package_dir / "review_supervision.json")
    if dest.is_file():
        cached = json.loads(dest.read_text(encoding="utf-8"))
        cur_inputs = dict(inputs_sha256)
        gt_after = cached.get("gt_sha256_after_gate")
        if gt_after and cur_inputs.get("ground_truth") == gt_after:
            # the label gate rewrote ground_truth.json after the key was computed
            cur_inputs["ground_truth"] = (cached.get("inputs_sha256") or {}).get("ground_truth")
        cached_policy = cached.get("review_policy_sha256")
        policy_matches = (
            cached_policy == policy_hash if cached_policy is not None else (not multi_agent)
        )
        if (
            cached.get("model") == model
            and cached.get("effort") == effort
            and cached.get("inputs_sha256") == cur_inputs
            and policy_matches
        ):
            return {**cached, "cached": True}

    label_gate: dict[str, Any] | None = None
    gt_sha_after_gate: str | None = None
    if (
        label_adjudication
        and str(gt.get("label") or "") in {"request_changes", "reject"}
        and (gt.get("anchors") or [])
    ):
        anchors_list = list(gt["anchors"])
        if all(a.get("blocking") is not None for a in anchors_list):
            label_gate = {
                "anchor_assessments": [
                    {
                        "index": i,
                        "blocking": bool(a.get("blocking")),
                        "category": str(a.get("category") or ""),
                        "rationale": "reused existing adjudication",
                    }
                    for i, a in enumerate(anchors_list)
                ],
                "label_supported": any(a.get("blocking") is True for a in anchors_list),
                "summary": "reused",
                "usage": {},
                "metadata": {},
                "reused": True,
            }
        else:
            post_path = package_dir / "post_review.patch"
            post_text = post_path.read_text(encoding="utf-8", errors="replace") if post_path.is_file() else ""
            label_gate = adjudicate_review_label(
                gt,
                pr_patch,
                post_text,
                llm=llm,
                model=model,
                effort=label_effort,
                lang=lang,
                timeout_sec=timeout_sec,
            )
            for a, assess in zip(anchors_list, label_gate["anchor_assessments"]):
                a["blocking"] = assess["blocking"]
                a["category"] = assess["category"]
            gt["anchors"] = anchors_list
            atomic_write_json(gt_path, gt)
            gt_sha_after_gate = sha256_file(gt_path)

    if label_gate is not None and not label_gate["label_supported"]:
        categories = sorted({a["category"] for a in label_gate["anchor_assessments"] if a["category"]})
        decision = {
            "decision": "reject",
            "findings": [
                "No anchor establishes a blocking defect under the Blocking Bar; "
                f"anchor categories: {', '.join(categories) or 'n/a'}. {label_gate.get('summary') or ''}".strip()
            ],
            "improvements": [],
            "revised_instruction": None,
        }
        distilled_fact = None
        if memory is not None:
            lock = memory_lock or _DEFAULT_MEMORY_LOCK
            topic_map = {
                "nit": "label-from-nit",
                "question": "label-from-question",
                "preference": "label-from-preference",
                "design": "label-from-preference",
                "test_coverage": "label-from-test-request",
                "policy": "non-technical-reject",
            }
            topic = next((topic_map[c] for c in categories if c in topic_map), "label-from-nit")
            with lock:
                distilled_fact = memory.record_lesson(
                    repo=str(gt.get("repo") or ""),
                    source_task_id=str(gt.get("task_id") or package_dir.name),
                    source_pr=gt.get("pr_number"),
                    paths=list(gt.get("changed_files") or []),
                    findings=list(decision["findings"]),
                    improvements=[],
                    kind="review_curation_feedback",
                    topic=topic,
                )
        record_short: dict[str, Any] = {
            **decision,
            "task_id": gt.get("task_id"),
            "repo": gt.get("repo"),
            "label": gt.get("label"),
            "model": model,
            "effort": effort,
            "applied_revision": False,
            "inputs_sha256": inputs_sha256,
            "gt_sha256_after_gate": gt_sha_after_gate,
            "review_policy_sha256": policy_hash,
            "risk_assessment": risk.to_dict(),
            "retrieved_pitfall_ids": [p["id"] for p in pitfalls],
            "distilled_fact_id": distilled_fact["id"] if distilled_fact else None,
            "label_adjudication": {
                "anchor_assessments": label_gate["anchor_assessments"],
                "label_supported": False,
                "summary": label_gate.get("summary"),
            },
            "usage": label_gate.get("usage") or {},
            "seconds": round(time.monotonic() - gate_started, 2),
        }
        atomic_write_json(dest, record_short)
        return record_short

    payload: dict[str, Any] = {
        "task_id": gt.get("task_id"),
        "repo": gt.get("repo"),
        "pr_context": pr_context,
        "pr_patch_excerpt": pr_patch[:48000],
        "pr_patch_truncated": len(pr_patch) > 48000,
        "ground_truth": {
            "label": gt.get("label"),
            "hardware": gt.get("hardware"),
            "changed_files": gt.get("changed_files"),
            "anchors": gt.get("anchors"),
            "revert_title": gt.get("revert_title"),
        },
        "historical_pitfalls": pitfalls,
    }
    if guidelines:
        payload["repo_review_guidelines"] = guidelines

    started = time.monotonic()
    multi_agent_trace: dict[str, Any] | None = None
    turn_usage: dict[str, Any] = {}
    turn_metadata: dict[str, Any] = {}

    if not multi_agent:
        turn = _structured_turn_with_retry(
            llm,
            prompt=json.dumps(payload, ensure_ascii=False),
            instructions=_get_review_curation_instructions(lang),
            output_schema=REVIEW_SCHEMA,
            model=model,
            effort=effort,
            timeout_sec=timeout_sec,
        )
        decision = _normalize_curation_decision(turn.data)
        turn_usage = turn.usage
        turn_metadata = turn.metadata
    elif risk.tier == "quick":
        quick_inst = _get_review_curation_instructions(lang) + _format_curation_guidelines(
            guidelines, lang
        )
        turn = _structured_turn_with_retry(
            llm,
            prompt=json.dumps(payload, ensure_ascii=False),
            instructions=quick_inst,
            output_schema=REVIEW_SCHEMA,
            model=model,
            effort="low",
            timeout_sec=timeout_sec,
        )
        decision = _normalize_curation_decision(turn.data)
        turn_usage = turn.usage
        turn_metadata = turn.metadata
        multi_agent_trace = {
            "enabled": True,
            "tier": "quick",
            "mode": "quick_single_pass",
            "raw_findings_count": 0 if decision["decision"] == "accept" else 1,
            "confirmed_blocking_count": 0 if decision["decision"] == "accept" else 1,
            "filtered_noise_count": 0,
        }
    else:
        lenses = build_review_curation_lenses(lang, review_guidelines=guidelines)
        voter_inst = get_review_curation_voter_instructions(lang, review_guidelines=guidelines)
        curation_bus = MessageBus(
            trace_id=str(gt.get("task_id") or package_dir.name),
            enforce_blind_isolation=False,
        )
        panel = run_multi_agent_review_panel(
            payload=payload,
            lenses=lenses,
            voter_instructions=voter_inst,
            llm=llm,
            default_model=model,
            tier=risk.tier,
            default_effort=effort,
            finder_models=finder_models,
            voter_models=voter_models,
            voter_count=voter_count,
            voter_quorum=voter_quorum,
            max_workers=max_panel_workers,
            max_nits=eff_max_nits,
            timeout_sec=timeout_sec,
            message_bus=curation_bus,
            enable_tiebreaker=True,
        )
        multi_agent_trace = {
            **panel.to_dict(),
            "protocol": summarize_trace(curation_bus.messages),
        }
        if not panel.confirmed_blocking:
            decision = {
                "decision": "accept",
                "findings": [
                    (
                        f"[multi-agent:{risk.tier}] 0 blocking curation issues confirmed "
                        f"({panel.raw_findings_count} raw, {len(panel.filtered_out)} filtered by voters)."
                    )
                ],
                "improvements": [],
                "revised_instruction": None,
            }
            turn_usage = panel.usage
            turn_metadata = {"provider": "multi-agent-panel", "synthesizer_skipped": True}
        else:
            synth_payload = {
                **payload,
                "risk_assessment": risk.to_dict(),
                "confirmed_blocking": panel.confirmed_blocking,
                "nits": panel.nits,
            }
            synth_turn = _structured_turn_with_retry(
                llm,
                prompt=json.dumps(synth_payload, ensure_ascii=False),
                instructions=get_review_curation_synthesizer_instructions(
                    lang, review_guidelines=guidelines
                ),
                output_schema=REVIEW_SCHEMA,
                model=model,
                effort="high" if risk.tier == "deep" else effort,
                timeout_sec=timeout_sec,
            )
            decision = _normalize_curation_decision(synth_turn.data)
            turn_usage = sum_usage([panel.usage, synth_turn.usage])
            turn_metadata = {**synth_turn.metadata, "synthesizer_skipped": False}

    if decision["decision"] == "revise" and isinstance(decision.get("revised_instruction"), str):
        sanitized_rev = sanitize_pr_text(decision["revised_instruction"])
        decision["revised_instruction"] = sanitized_rev or None
        if decision["revised_instruction"] is None:
            raise ValueError("Empty revision cannot approve a review task")
    _validate_curation_decision(decision)

    skeptic = None
    skeptic_uncertain = False
    if skeptic_model and decision["decision"] == "accept":
        challenge = _structured_turn_with_retry(
            llm, model=skeptic_model, effort=label_effort, timeout_sec=timeout_sec,
            prompt=json.dumps({"context": pr_context, "patch": pr_patch[:48000]}, ensure_ascii=False),
            instructions=(
                "Independently challenge both interpretations of this change. Identify the public "
                "contract and the strongest case for an intentional behavior change. Report block "
                "only for a concrete release-blocking regression, not style, preference or a changed "
                "result alone. Return uncertain if the contract or evidence is insufficient."
            ),
            output_schema={
                "type": "object", "additionalProperties": False, "required": ["decision", "reason"],
                "properties": {
                    "decision": {"type": "string", "enum": ["block", "allow", "uncertain"]},
                    "reason": {"type": "string"},
                },
            },
        )
        skeptic = {**challenge.data, "model": skeptic_model}
        turn_usage = sum_usage([turn_usage, challenge.usage])
        expected = "allow" if gt["label"] == "merge_ready" else "block"
        if skeptic.get("decision") != expected:
            skeptic_uncertain = skeptic.get("decision") == "uncertain"
            decision.update(decision="reject", findings=[f"Needs adjudication: {skeptic.get('reason')}"])

    applied_revision = False
    if (
        apply_revisions
        and decision["decision"] == "revise"
        and isinstance(decision.get("revised_instruction"), str)
        and decision["revised_instruction"].strip()
    ):
        ctx_path.write_text(decision["revised_instruction"], encoding="utf-8")
        applied_revision = True

    distilled_fact: dict[str, Any] | None = None
    if memory is not None and decision["decision"] in {"revise", "reject"} and not skeptic_uncertain:
        lock = memory_lock or _DEFAULT_MEMORY_LOCK
        with lock:
            distilled_fact = memory.record_lesson(
                repo=str(gt.get("repo") or ""),
                source_task_id=str(gt.get("task_id") or package_dir.name),
                source_pr=gt.get("pr_number"),
                paths=list(gt.get("changed_files") or []),
                findings=list(decision.get("findings") or []),
                improvements=list(decision.get("improvements") or []),
                kind="review_curation_feedback",
            )

    if applied_revision and reverify_revisions:
        recheck = supervise_review_package(
            package_dir,
            llm=llm,
            model=model,
            effort=effort,
            lang=lang,
            memory=memory,
            memory_lock=memory_lock,
            destination=destination,
            apply_revisions=False,
            reverify_revisions=False,
            timeout_sec=timeout_sec,
            multi_agent=multi_agent,
            review_depth=review_depth,
            repo_profile=repo_profile,
            finder_models=finder_models,
            voter_models=voter_models,
            voter_count=voter_count,
            voter_quorum=voter_quorum,
            max_panel_workers=max_panel_workers,
            max_nits=max_nits,
            label_adjudication=label_adjudication,
            label_effort=label_effort,
            skeptic_model=skeptic_model,
        )
        recheck["applied_revision"] = True
        recheck["reverified_after_revision"] = True
        atomic_write_json(dest, recheck)
        return recheck

    record: dict[str, Any] = {
        **decision,
        "task_id": gt.get("task_id"),
        "repo": gt.get("repo"),
        "label": gt.get("label"),
        "model": model,
        "effort": effort,
        "applied_revision": applied_revision,
        "skeptic": skeptic,
        "inputs_sha256": inputs_sha256,
        "review_policy_sha256": policy_hash,
        "risk_assessment": risk.to_dict(),
        "retrieved_pitfall_ids": [p["id"] for p in pitfalls],
        "distilled_fact_id": distilled_fact["id"] if distilled_fact else None,
        "gt_sha256_after_gate": gt_sha_after_gate,
        "usage": turn_usage,
        "seconds": round(time.monotonic() - started, 2),
        **turn_metadata,
    }
    if multi_agent_trace is not None:
        record["multi_agent"] = multi_agent_trace
    if label_gate is not None:
        record["label_adjudication"] = {
            "anchor_assessments": label_gate["anchor_assessments"],
            "label_supported": True,
            "summary": label_gate.get("summary"),
        }
    atomic_write_json(dest, record)
    return record


def supervise_review_batch(
    packages_dir: Path,
    *,
    llm: StructuredLLMProvider | None = None,
    model: str = "gpt-4.1",
    effort: str = "low",
    lang: str = "en",
    memory_dir: Path | None = None,
    workers: int = 3,
    task_ids: list[str] | None = None,
    apply_revisions: bool = False,
    reverify_revisions: bool = False,
    out_path: Path | None = None,
    timeout_sec: int = 180,
    multi_agent: bool = False,
    review_depth: str = "auto",
    repo_profiles: dict[str, RepoProfile] | None = None,
    finder_models: tuple[str, ...] = (),
    voter_models: tuple[str, ...] = (),
    voter_count: int = 2,
    voter_quorum: int | None = None,
    max_panel_workers: int = 3,
    max_nits: int = 2,
    label_adjudication: bool = True,
    label_effort: str = "medium",
    skeptic_model: str | None = None,
) -> dict[str, Any]:
    """Run independent Reviewer Gate across packaged tasks with pitfall memory distillation."""
    provider = llm or OpenAICompatibleProvider()
    memory = PitfallMemoryStore(memory_dir) if memory_dir else None
    mem_lock = threading.Lock()
    profiles = repo_profiles or {}

    manifest = json.loads((packages_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = [t for t in (manifest.get("tasks") or []) if t.get("status") == "ok"]
    if task_ids:
        wanted = set(task_ids)
        entries = [t for t in entries if t["task_id"] in wanted]

    def _run_one(entry: dict[str, Any]) -> dict[str, Any]:
        tid = str(entry["task_id"])
        pkg_dir = _resolve_package_dir(str(entry["package_dir"]), packages_dir)
        repo_name = str(entry.get("repo") or "").strip().lower()
        profile = profiles.get(repo_name)
        try:
            rec = supervise_review_package(
                pkg_dir,
                llm=provider,
                model=model,
                effort=effort,
                lang=lang,
                memory=memory,
                memory_lock=mem_lock,
                apply_revisions=apply_revisions,
                reverify_revisions=reverify_revisions,
                timeout_sec=timeout_sec,
                multi_agent=multi_agent,
                review_depth=review_depth,
                repo_profile=profile,
                finder_models=finder_models,
                voter_models=voter_models,
                voter_count=voter_count,
                voter_quorum=voter_quorum,
                max_panel_workers=max_panel_workers,
                max_nits=max_nits,
                label_adjudication=label_adjudication,
                label_effort=label_effort,
                skeptic_model=skeptic_model,
            )
            return {
                "task_id": tid,
                "repo": entry.get("repo"),
                "label": entry.get("label"),
                "status": "ok",
                "decision": rec["decision"],
                "skeptic": rec.get("skeptic"),
                "package_digest": package_digest(pkg_dir),
                "applied_revision": bool(rec.get("applied_revision")),
                "findings": rec["findings"],
                "improvements": rec["improvements"],
                "distilled_fact_id": rec.get("distilled_fact_id"),
                "retrieved_pitfall_ids": rec.get("retrieved_pitfall_ids") or [],
                "risk_assessment": rec.get("risk_assessment"),
                "multi_agent": rec.get("multi_agent"),
            }
        except Exception as exc:
            return {
                "task_id": tid,
                "repo": entry.get("repo"),
                "label": entry.get("label"),
                "status": "error",
                "error": str(exc),
            }

    results_by_id: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(entries) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, e): e["task_id"] for e in entries}
            for fut in as_completed(futs):
                res = fut.result()
                results_by_id[res["task_id"]] = res
    else:
        for e in entries:
            res = _run_one(e)
            results_by_id[res["task_id"]] = res

    ordered = [results_by_id[e["task_id"]] for e in entries]
    counts = {
        "total": len(ordered),
        "accept": sum(1 for r in ordered if r.get("decision") == "accept"),
        "revise": sum(1 for r in ordered if r.get("decision") == "revise"),
        "reject": sum(1 for r in ordered if r.get("decision") == "reject"),
        "error": sum(1 for r in ordered if r.get("status") == "error"),
    }
    by_risk_tier = {
        tier: sum(
            1
            for r in ordered
            if (r.get("risk_assessment") or {}).get("tier") == tier
        )
        for tier in ("quick", "standard", "deep")
    }
    ma_rows = [r.get("multi_agent") for r in ordered if isinstance(r.get("multi_agent"), dict)]
    multi_agent_stats = {
        "enabled": bool(multi_agent),
        "review_depth": review_depth,
        "raw_findings_total": sum(int(m.get("raw_findings_count") or 0) for m in ma_rows),
        "confirmed_blocking_total": sum(int(m.get("confirmed_blocking_count") or 0) for m in ma_rows),
        "filtered_noise_total": sum(int(m.get("filtered_noise_count") or 0) for m in ma_rows),
    }
    approved_ids = [
        r["task_id"]
        for r in ordered
        if r.get("decision") == "accept"
    ]
    memory_facts_total = (
        len((memory.load_snapshot().get("facts") or {})) if memory is not None else 0
    )
    report = {
        "model": model,
        "effort": effort,
        "counts": counts,
        "by_risk_tier": by_risk_tier,
        "multi_agent_stats": multi_agent_stats,
        "approved_task_ids": approved_ids,
        "memory_facts_total": memory_facts_total,
        "tasks": ordered,
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


def arbitrate_review_trials(
    package_dir: Path,
    model_results: dict[str, dict[str, Any]],
    *,
    llm: StructuredLLMProvider,
    model: str,
    effort: str = "low",
    lang: str = "en",
    memory: PitfallMemoryStore | None = None,
    memory_lock: threading.Lock | None = None,
    destination: Path | None = None,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Arbitrate multi-model review disagreements, errors, or all-non-positive scores."""
    pending = [
        row["grade"] for row in model_results.values()
        if isinstance(row.get("grade"), dict) and (
            row["grade"].get("score_eligible") is False
            or row["grade"].get("needs_adjudication") is True
        )
    ]
    if pending:
        return {
            "task_id": pending[0].get("task_id") or package_dir.name,
            "classification": "PENDING_REVIEW",
            "score_eligible": False,
            "evidence": sorted({
                grade.get("adjudication_reason") or "ineligible_grader_result" for grade in pending
            }),
            "recommended_action": "independent_review",
        }
    decisions = {
        r["grade"]["predicted_decision"]
        for r in model_results.values()
        if r.get("status") == "ok" and isinstance(r.get("grade"), dict)
    }
    any_error = any(r.get("status") != "ok" for r in model_results.values())
    disagreement = len(decisions) > 1
    ok_grades = [
        r["grade"]
        for r in model_results.values()
        if r.get("status") == "ok" and isinstance(r.get("grade"), dict)
    ]
    all_nonpositive = bool(ok_grades) and all(float(g.get("total_score", 0.0)) <= 0.0 for g in ok_grades)

    gt_label_early = ""
    try:
        gt_label_early = str(
            json.loads((package_dir / "ground_truth.json").read_text(encoding="utf-8")).get("label") or ""
        )
    except (OSError, ValueError):
        gt_label_early = ""

    def _hit(grade: dict[str, Any]) -> bool:
        if "anchor_hit" in grade:
            return bool(grade.get("anchor_hit"))
        return float(grade.get("localization_score", 0.0) or 0.0) > 0.0

    all_blocking_unanchored = (
        gt_label_early in {"request_changes", "reject"}
        and bool(ok_grades)
        and all(g.get("predicted_decision") != "merge_ready" for g in ok_grades)
        and not any(_hit(g) for g in ok_grades)
    )

    if not (any_error or disagreement or all_nonpositive or all_blocking_unanchored):
        return {
            "task_id": package_dir.name,
            "classification": "NONE",
            "score_eligible": True,
            "evidence": ["paired reviewers agreed with positive score"],
            "recommended_action": "freeze",
        }

    blind_dir = package_dir / "blind"
    ctx_path = blind_dir / "PR_CONTEXT.md"
    patch_path = blind_dir / "pr.patch"
    gt_path = package_dir / "ground_truth.json"

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    pr_context = ctx_path.read_text(encoding="utf-8")
    pr_patch = patch_path.read_text(encoding="utf-8", errors="replace")

    model_names = sorted(model_results.keys())
    task_id = str(gt.get("task_id") or package_dir.name)
    ordered_models = sorted(
        model_names,
        key=lambda m: hashlib.sha256(f"{task_id}:{m}".encode("utf-8")).digest(),
    )

    anonymized_map: dict[str, str] = {}
    trial_views: dict[str, Any] = {}
    for idx, m_name in enumerate(ordered_models):
        anon_id = f"Model {chr(ord('A') + idx)}"
        anonymized_map[anon_id] = m_name
        res = model_results[m_name]
        grade = res.get("grade") or {}
        raw_verdict = res.get("verdict")
        view: dict[str, Any] = {
            "status": res.get("status"),
            "predicted_decision": grade.get("predicted_decision"),
            "total_score": grade.get("total_score"),
            "poc_verified": res.get("poc_verified", False),
        }
        if res.get("error"):
            view["error"] = _redact_model_identities(str(res["error"])[:800], model_names)
        if isinstance(raw_verdict, dict):
            view["verdict"] = json.loads(
                _redact_model_identities(
                    json.dumps(raw_verdict, ensure_ascii=False)[:4000], model_names
                )
            )
        trial_views[anon_id] = view

    input_hash = hashlib.sha256(
        json.dumps(
            {
                "task_id": task_id,
                "model": model,
                "effort": effort,
                "trials": trial_views,
                "pr_context_sha": sha256_file(ctx_path),
                "pr_patch_sha": sha256_file(patch_path),
                "gt_sha": sha256_file(gt_path),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    dest = destination or (package_dir / "review_arbitration.json")
    if dest.is_file():
        cached = json.loads(dest.read_text(encoding="utf-8"))
        if cached.get("input_sha256") == input_hash:
            return {**cached, "cached": True}

    payload = {
        "task_id": task_id,
        "repo": gt.get("repo"),
        "pr_context": pr_context,
        "pr_patch_excerpt": pr_patch[:12000],
        "ground_truth": {
            "label": gt.get("label"),
            "hardware": gt.get("hardware"),
            "changed_files": gt.get("changed_files"),
            "anchors": gt.get("anchors"),
            "revert_title": gt.get("revert_title"),
        },
        "trials": trial_views,
    }

    started = time.monotonic()
    turn = _structured_turn_with_retry(
        llm,
        prompt=json.dumps(payload, ensure_ascii=False),
        instructions=_get_review_arbitrator_instructions(lang),
        output_schema=ARBITRATOR_SCHEMA,
        model=model,
        effort=effort,
        timeout_sec=timeout_sec,
    )
    raw_verdict = turn.data
    raw_cls = (
        raw_verdict.get("classification")
        or raw_verdict.get("category")
        or raw_verdict.get("root_cause")
        or ""
    )
    classification = str(raw_cls).strip().upper()
    action_map = {
        "MODEL_FAILURE": "freeze",
        "JUDGE_BUG": "rework_judge",
        "SPEC_AMBIGUITY": "rework_spec",
        "HARNESS_OR_ENV": "infra_retry",
    }
    raw_ev = raw_verdict.get("evidence")
    if isinstance(raw_ev, str):
        evidence = [raw_ev.strip()] if raw_ev.strip() else []
    else:
        evidence = [str(e).strip() for e in (raw_ev or []) if str(e).strip()]
    verdict = {
        "classification": classification,
        "score_eligible": raw_verdict.get("score_eligible", classification == "MODEL_FAILURE"),
        "evidence": evidence,
        "recommended_action": raw_verdict.get(
            "recommended_action", action_map.get(classification, "")
        ),
    }
    validate_arbitration_verdict(verdict)

    distilled_fact: dict[str, Any] | None = None
    if memory is not None and verdict["classification"] in {"JUDGE_BUG", "SPEC_AMBIGUITY"}:
        lock = memory_lock or _DEFAULT_MEMORY_LOCK
        with lock:
            distilled_fact = memory.record_lesson(
                repo=str(gt.get("repo") or ""),
                source_task_id=task_id,
                source_pr=gt.get("pr_number"),
                paths=list(gt.get("changed_files") or []),
                findings=list(verdict.get("evidence") or []),
                improvements=[f"Arbitration action: {verdict['recommended_action']}"],
                kind=f"review_arbitration_{verdict['classification'].lower()}",
            )

    record = {
        **verdict,
        "task_id": task_id,
        "ground_truth_label": gt.get("label"),
        "anonymized_map": anonymized_map,
        "input_sha256": input_hash,
        "distilled_fact_id": distilled_fact["id"] if distilled_fact else None,
        "model": model,
        "effort": effort,
        "usage": turn.usage,
        "seconds": round(time.monotonic() - started, 2),
        **turn.metadata,
    }
    atomic_write_json(dest, record)
    return record


def arbitrate_review_reports(
    packages_dir: Path,
    report_paths: list[Path],
    *,
    llm: StructuredLLMProvider | None = None,
    model: str = "gpt-4.1",
    effort: str = "low",
    lang: str = "en",
    memory_dir: Path | None = None,
    workers: int = 2,
    out_path: Path | None = None,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Pair multiple `review-eval` report files by task_id and arbitrate disagreements."""
    if len(report_paths) < 2:
        raise ValueError("arbitrate_review_reports requires at least 2 report files")
    provider = llm or OpenAICompatibleProvider()
    memory = PitfallMemoryStore(memory_dir) if memory_dir else None
    mem_lock = threading.Lock()

    manifest = json.loads((packages_dir / "manifest.json").read_text(encoding="utf-8"))
    pkg_map = {
        t["task_id"]: _resolve_package_dir(str(t["package_dir"]), packages_dir)
        for t in (manifest.get("tasks") or [])
        if t.get("status") == "ok"
    }

    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    protocols = set()
    for rp in report_paths:
        rep = json.loads(rp.read_text(encoding="utf-8"))
        protocols.add((rep.get("release_id"), rep.get("scoring_version")))
        m_name = str(rep.get("model") or rp.stem)
        label = m_name
        repeat = 1
        while label in by_model:
            repeat += 1
            label = f"{m_name} (repeat {repeat})"
        trials = rep.get("tasks") or []
        by_model[label] = {item["task_id"]: item for item in trials}
        if len(by_model[label]) != len(trials):
            raise ValueError("Duplicate task in review arbitration report")
    if len(protocols) != 1:
        raise ValueError("Review arbitration requires a common release and scoring version")

    shared_ids = sorted(set.intersection(*(set(m.keys()) for m in by_model.values())))

    def _run_one(tid: str) -> dict[str, Any]:
        pkg_dir = pkg_map.get(tid) or (packages_dir / tid)
        paired = {m: by_model[m][tid] for m in sorted(by_model)}
        return arbitrate_review_trials(
            pkg_dir,
            paired,
            llm=provider,
            model=model,
            effort=effort,
            lang=lang,
            memory=memory,
            memory_lock=mem_lock,
            timeout_sec=timeout_sec,
        )

    results_by_id: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(shared_ids) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, tid): tid for tid in shared_ids}
            for fut in as_completed(futs):
                tid = futs[fut]
                results_by_id[tid] = fut.result()
    else:
        for tid in shared_ids:
            results_by_id[tid] = _run_one(tid)

    ordered = [results_by_id[tid] for tid in shared_ids]
    by_class: dict[str, int] = {}
    for r in ordered:
        cls = str(r.get("classification") or "NONE")
        by_class[cls] = by_class.get(cls, 0) + 1

    summary = {
        "total": len(ordered),
        "score_eligible": sum(1 for r in ordered if r.get("score_eligible")),
        "by_classification": by_class,
        "memory_facts_total": (
            len((memory.load_snapshot().get("facts") or {})) if memory is not None else 0
        ),
    }
    report = {
        "model": model,
        "effort": effort,
        "reports": [str(p) for p in report_paths],
        "summary": summary,
        "tasks": ordered,
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report
