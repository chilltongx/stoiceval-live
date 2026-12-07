"""Markdown and JSON reporting for completed, score-eligible paired evaluations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote


def render_markdown_report(report: dict[str, Any], out_dir: Path) -> str:
    models: list[str] = list(report.get("models") or [])
    tasks: list[dict[str, Any]] = list(report.get("tasks") or [])
    paired = [
        row
        for row in tasks
        if row.get("status") == "evaluated" and row.get("score_eligible", True)
    ]

    def link(label: str, path: str | Path) -> str:
        return f"[{label}]({quote(os.path.relpath(str(path), str(out_dir)))})"

    parts = [
        "# StoicEval Live Evaluation Report",
        "",
        f"Evaluated **{len(tasks)}** candidate task(s); **{len(paired)}** achieved score-eligible paired verdicts.",
        "",
    ]
    if models:
        parts += [
            "| Solver | Strict Resolve@1 | Avg Gated Fix Rate |",
            "|---|---:|---:|",
        ]
        for model in models:
            passed = sum(
                (row.get("models") or {}).get(model, {}).get("verdict") == "pass"
                for row in paired
            )
            fix_rates = [
                float(
                    (row.get("models") or {})
                    .get(model, {})
                    .get(
                        "gated_fix_rate",
                        1.0 if (row.get("models") or {}).get(model, {}).get("verdict") == "pass" else 0.0,
                    )
                )
                for row in paired
            ]
            avg_fix = (sum(fix_rates) / len(fix_rates)) if fix_rates else 0.0
            parts.append(f"| `{model}` | {passed}/{len(paired)} | {avg_fix:.2%} |")
        parts += [
            "",
            "| Task | Review | " + " | ".join(f"`{m}`" for m in models) + " |",
            "|---|---|" + "|".join("---" for _ in models) + "|",
        ]
        for row in paired:
            review_cell = link("accept", row["review"]) if row.get("review") else "accept"
            grade_cells = []
            for model in models:
                info = (row.get("models") or {}).get(model, {})
                verdict = str(info.get("verdict", "unknown"))
                fix_rate = info.get("gated_fix_rate")
                label = verdict
                if verdict == "fail" and isinstance(fix_rate, (int, float)) and fix_rate > 0:
                    label = f"fail (fix={fix_rate:.2f})"
                attempt = info.get("attempt")
                if attempt and (Path(attempt) / "grade.log").is_file():
                    grade_cells.append(link(label, Path(attempt) / "grade.log"))
                else:
                    grade_cells.append(label)
            parts.append(
                f"| `{row['id']}` | {review_cell} | " + " | ".join(grade_cells) + " |"
            )

    excluded = [r for r in tasks if r not in paired]
    if excluded:
        parts += ["", "## Excluded / Pending Rework", ""]
        for row in excluded:
            if not row.get("score_eligible", True):
                cls = row.get("score_audit_classification") or "AUDIT_HOLD"
                rec = row.get("score_audit_record")
                suffix = f" ({link('arbitration', rec)})" if rec else ""
                parts.append(f"- `{row['id']}` — withdrawn from scoring [`{cls}`]{suffix}")
                continue
            status = row.get("status", "unknown")
            reason = str(row.get("error") or "").replace("\n", " ")
            record = row.get("record") or row.get("review")
            if record and status in {"revise", "reject"} and Path(record).is_file():
                decision = json.loads(Path(record).read_text(encoding="utf-8"))
                reason = " ".join(
                    decision.get("improvements") or decision.get("findings") or []
                )
            suffix = f" ({link('record', record)})" if record else ""
            parts.append(f"- `{row['id']}` (`{status}`) {reason}{suffix}")
    return "\n".join(parts) + "\n"
