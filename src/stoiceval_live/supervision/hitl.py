"""Human-in-the-Loop (HITL) escalation, checkpoint pause/resume, and memory feedback."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from stoiceval_live.utils import atomic_write_json, utc_now_iso

if TYPE_CHECKING:
    from stoiceval_live.memory.pitfall_memory import PitfallMemoryStore
    from stoiceval_live.supervision.multi_agent import MultiAgentPanelResult

HITL_DISAGREEMENT = "DISAGREEMENT_ESCALATION"
HITL_PRE_BLOCK_SIGNOFF = "PRE_BLOCK_SIGNOFF"

VALID_HITL_ACTIONS: frozenset[str] = frozenset(
    {
        "approve",
        "confirm_blocking",
        "dismiss",
        "downgrade_merge_ready",
        "add_guidance",
    }
)


@dataclass
class HitlRequest:
    """Structured human-intervention prompt emitted when a review hits an escalation gate."""

    point: str
    task_id: str
    repo: str
    summary: str
    options: list[str]
    context: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HitlRequest:
        return cls(
            point=str(data["point"]),
            task_id=str(data["task_id"]),
            repo=str(data.get("repo") or ""),
            summary=str(data.get("summary") or ""),
            options=[str(x) for x in (data.get("options") or [])],
            context=dict(data.get("context") or {}),
            created_at=str(data.get("created_at") or utc_now_iso()),
        )


@dataclass
class HitlResponse:
    """Human decision returned interactively, via script, or from a resumed checkpoint."""

    action: str
    note: str = ""
    selected_finding_ids: list[str] = field(default_factory=list)
    reviewer: str = "human"
    decided_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HitlResponse:
        action = str(data.get("action") or "").strip()
        if action not in VALID_HITL_ACTIONS:
            raise ValueError(f"Invalid HITL action: {action!r}")
        return cls(
            action=action,
            note=str(data.get("note") or ""),
            selected_finding_ids=[
                str(x) for x in (data.get("selected_finding_ids") or []) if str(x).strip()
            ],
            reviewer=str(data.get("reviewer") or "human"),
            decided_at=str(data.get("decided_at") or utc_now_iso()),
        )


class HitlPauseException(RuntimeError):
    """Raised by CheckpointHitlHandler when human input is required before continuing."""

    def __init__(self, checkpoint_path: Path, request: HitlRequest) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.request = request
        super().__init__(
            f"HITL pause at {request.point} for {request.task_id}; checkpoint={self.checkpoint_path}"
        )


class HitlHandler(Protocol):
    """Protocol for handling human-intervention requests."""

    def handle(self, request: HitlRequest) -> HitlResponse: ...


class AutoApproveHitlHandler:
    """Non-interactive handler for automated runs (approves signoffs, dismisses splits)."""

    def __init__(self, *, disagreement_action: str = "dismiss") -> None:
        if disagreement_action not in VALID_HITL_ACTIONS:
            raise ValueError(f"Invalid default disagreement_action: {disagreement_action!r}")
        self.disagreement_action = disagreement_action

    def handle(self, request: HitlRequest) -> HitlResponse:
        if request.point == HITL_PRE_BLOCK_SIGNOFF:
            action = "approve" if "approve" in request.options else request.options[0]
            return HitlResponse(action=action, reviewer="auto")
        action = (
            self.disagreement_action
            if self.disagreement_action in request.options
            else request.options[0]
        )
        return HitlResponse(action=action, reviewer="auto")


class ScriptedHitlHandler:
    """Deterministic HITL handler backed by a point/task_id map or callback."""

    def __init__(
        self,
        responses: dict[str, HitlResponse] | Callable[[HitlRequest], HitlResponse],
    ) -> None:
        self._responses = responses
        self.requests: list[HitlRequest] = []

    def handle(self, request: HitlRequest) -> HitlResponse:
        self.requests.append(request)
        if callable(self._responses):
            resp = self._responses(request)
        else:
            key_specific = f"{request.task_id}:{request.point}"
            if key_specific in self._responses:
                resp = self._responses[key_specific]
            elif request.point in self._responses:
                resp = self._responses[request.point]
            elif request.task_id in self._responses:
                resp = self._responses[request.task_id]
            else:
                raise KeyError(f"No scripted HITL response for {key_specific}")
        if resp.action not in request.options:
            raise ValueError(
                f"Scripted action {resp.action!r} not in allowed options {request.options}"
            )
        return resp


class CliInteractiveHitlHandler:
    """Interactive terminal prompt handler for live CLI demonstrations."""

    def handle(self, request: HitlRequest) -> HitlResponse:
        print("\n" + "=" * 68)
        print(f"[HITL:{request.point}] task={request.task_id} repo={request.repo}")
        print(request.summary)
        contested = request.context.get("contested_findings") or []
        if contested:
            print("\nContested findings:")
            for item in contested:
                print(
                    f"  - {item.get('id')} ({item.get('path')}:{item.get('line')}) "
                    f"[{item.get('votes_for')}/{item.get('votes_total')} votes]: "
                    f"{item.get('summary')}"
                )
        verdict = request.context.get("verdict")
        if isinstance(verdict, dict):
            print(
                f"\nProposed verdict: {verdict.get('decision')} "
                f"(confidence={verdict.get('confidence')})"
            )
            for issue in verdict.get("issues") or []:
                print(
                    f"  * {issue.get('path')}:{issue.get('line')} "
                    f"[{issue.get('category')}] {issue.get('summary')}"
                )
        print("\nOptions:", ", ".join(request.options))
        while True:
            raw_action = input(f"Choose action [{'/'.join(request.options)}]: ").strip()
            if raw_action in request.options:
                break
            print(f"Invalid option {raw_action!r}; choose from {request.options}")
        note = input("Optional maintainer note (press Enter to skip): ").strip()
        selected: list[str] = []
        if contested and raw_action in {"confirm_blocking", "dismiss"}:
            raw_ids = input(
                "Optional comma-separated finding IDs (Enter for all contested): "
            ).strip()
            if raw_ids:
                selected = [x.strip() for x in raw_ids.split(",") if x.strip()]
        return HitlResponse(action=raw_action, note=note, selected_finding_ids=selected)


def _safe_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


class CheckpointHitlHandler:
    """Durable file-backed HITL handler supporting asynchronous pause and resume."""

    def __init__(
        self,
        checkpoint_dir: Path,
        *,
        decision_path: Path | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.decision_path = Path(decision_path) if decision_path is not None else None

    def _paths_for(self, request: HitlRequest) -> tuple[Path, Path]:
        slug = f"{_safe_slug(request.task_id)}.{_safe_slug(request.point)}"
        ckpt_path = self.checkpoint_dir / f"{slug}.checkpoint.json"
        dec_path = self.decision_path or (self.checkpoint_dir / f"{slug}.decision.json")
        return ckpt_path, dec_path

    def handle(self, request: HitlRequest) -> HitlResponse:
        ckpt_path, dec_path = self._paths_for(request)
        if dec_path.is_file():
            raw = json.loads(dec_path.read_text(encoding="utf-8"))
            resp = HitlResponse.from_dict(raw)
            if resp.action not in request.options:
                raise ValueError(
                    f"Saved decision action {resp.action!r} not in options {request.options}"
                )
            return resp

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            ckpt_path,
            {
                "status": "WAITING_HUMAN",
                "request": request.to_dict(),
                "decision_path": str(dec_path),
            },
        )
        raise HitlPauseException(ckpt_path, request)


def save_hitl_decision(checkpoint_path: Path, response: HitlResponse) -> Path:
    """Validate and persist a human decision for a paused HITL checkpoint."""
    ckpt_path = Path(checkpoint_path)
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    req = HitlRequest.from_dict(ckpt["request"])
    if response.action not in req.options:
        raise ValueError(
            f"Decision action {response.action!r} is not allowed for {req.point}: {req.options}"
        )
    dec_path = Path(ckpt["decision_path"])
    atomic_write_json(dec_path, response.to_dict())
    return dec_path


def detect_voter_disagreement(panel_result: MultiAgentPanelResult) -> list[dict[str, Any]]:
    """Return contested findings where Voters split or confirmed without unanimity."""
    contested: list[dict[str, Any]] = []
    for item in panel_result.filtered_out:
        votes_for = int(item.get("votes_for") or 0)
        if votes_for > 0:
            contested.append({**item, "disagreement_kind": "split_rejected"})
    for item in panel_result.confirmed_blocking:
        votes_for = int(item.get("votes_for") or 0)
        votes_total = int(item.get("votes_total") or 0)
        if 0 < votes_for < votes_total:
            contested.append({**item, "disagreement_kind": "split_confirmed"})
    return contested


def record_hitl_feedback_to_memory(
    memory: PitfallMemoryStore | None,
    *,
    repo: str,
    task_id: str,
    pr_number: int | None,
    paths: list[str],
    request: HitlRequest,
    response: HitlResponse,
) -> dict[str, Any] | None:
    """Distill human HITL overrides or notes into PitfallMemoryStore with zero LLM tokens."""
    if memory is None:
        return None
    override_actions = {"dismiss", "downgrade_merge_ready", "confirm_blocking", "add_guidance"}
    note = response.note.strip()
    if not note and response.action not in override_actions:
        return None
    findings = [f"[{request.point}] {request.summary}"]
    if response.selected_finding_ids:
        findings.append(f"Targeted findings: {', '.join(response.selected_finding_ids)}")
    improvements = [f"Human HITL action={response.action}" + (f": {note}" if note else "")]
    return memory.record_lesson(
        repo=repo,
        source_task_id=task_id,
        source_pr=pr_number,
        paths=paths,
        findings=findings,
        improvements=improvements,
        kind=f"human_hitl_{request.point.lower()}",
    )
